/* Networked control loop: sensor -> link -> controller -> link -> actuator.
   Each CPU and the shared link serve one job at a time and keep only the
   newest waiting job (a stale sample is worthless to a controller). */
#include <math.h>
#include <stdint.h>
#include <string.h>

static uint64_t s;
static double unif(void){ s^=s<<13; s^=s>>7; s^=s<<17; return (double)(s>>11)*(1.0/9007199254740992.0); }
static double gauss(void){ return sqrt(-2*log(unif()+1e-300))*cos(6.283185307179586*unif()); }

#define QLEN 1024
typedef struct {
  double h, dt, T, clock;                      /* period, plant step, run length, Hz */
  double sign_base, sign_retry, sign_p, verify;/* cycles */
  double nbytes, rate, payload, over, gap, backoff;
  double extra_delay, umax, noise;             /* fixed delay for validation */
  double th_max, x_max, th0;
} Cfg;

static double sign_time(const Cfg *c){
  double k = 0;                                /* failed attempts */
  if (c->sign_p < 1) k = floor(log(1-unif())/log(1-c->sign_p));
  return (c->sign_base + c->sign_retry*k)/c->clock;
}
static double tx_time(const Cfg *c){
  if (c->rate <= 0) return 0;
  int frames = (int)ceil(c->nbytes/c->payload); double t = 0, left = c->nbytes;
  for (int i=0;i<frames;i++){
    double p = left < c->payload ? left : c->payload; left -= p;
    t += (p + c->over)*8/c->rate + c->gap + unif()*c->backoff;
  }
  return t;
}

/* resources: 0 sensor CPU, 1 link, 2 controller CPU, 3 actuator CPU */
enum { SIGN, UP, CTRL, DOWN, ACT, NSTAGE };
static const int RES[NSTAGE] = {0,1,2,1,3};
typedef struct { int busy, stage, waiting; double done, ts, x[4], u;
                 int w_stage; double w_ts, w_x[4], w_u; } Res;

static void start(const Cfg *c, const double K[4], Res *r, int stage, double now,
                  double ts, const double x[4], double u){
  double d = 0;
  if (stage==SIGN) d = sign_time(c);
  else if (stage==UP || stage==DOWN) d = tx_time(c);
  else if (stage==CTRL){
    u = 0; for(int i=0;i<4;i++) u -= K[i]*x[i];
    d = c->verify/c->clock + sign_time(c);
  } else d = c->verify/c->clock;
  r->busy=1; r->stage=stage; r->done=now+d; r->ts=ts; r->u=u; memmove(r->x,x,sizeof r->x);
}
static void offer(const Cfg *c, const double K[4], Res *res, int stage, double now,
                  double ts, const double x[4], double u){
  Res *r = &res[RES[stage]];
  if (!r->busy) start(c,K,r,stage,now,ts,x,u);
  else { r->waiting=1; r->w_stage=stage; r->w_ts=ts; r->w_u=u; memcpy(r->w_x,x,sizeof r->w_x); }
}

/* out: [0] mean stage cost, [1] failed (0/1), [2] updates applied,
   delays[]: sample-to-actuation delay of each applied update */
static void run_impl(const Cfg *c, const double *Ad, const double *Bd, const double *K,
         const double *Q, double R, uint64_t seed, double *out,
         double *delays, int max_delays, double *trace, int stride){
  s = seed*0x9E3779B97F4A7C15ULL + 1; for(int i=0;i<10;i++) unif();
  double x[4] = {0,0,c->th0,0}, u = 0, J = 0, next_sample = 0;
  Res res[4]; memset(res,0,sizeof res);
  double q_at[QLEN], q_u[QLEN]; int head=0, tail=0;
  int n = (int)(c->T/c->dt + 0.5), applied = 0, failed = 0, k;
  for (k=0;k<n;k++){
    double t = k*c->dt;
    if (trace && k % stride == 0) trace[k / stride] = x[2];   /* pole angle, for the time-trace figure */
    if (t + 1e-9 >= next_sample){ offer(c,K,res,SIGN,t,t,x,0); next_sample += c->h; }
    for (int pass=0;pass<NSTAGE;pass++){          /* allow zero-delay chains */
      int moved = 0;
      for (int i=0;i<4;i++){
        Res *r=&res[i];
        if (!r->busy || r->done > t+1e-9) continue;
        int st=r->stage; double ts=r->ts, uu=r->u, xx[4]; memcpy(xx,r->x,sizeof xx);
        r->busy=0; moved=1;
        if (st==ACT){ q_at[tail%QLEN]=t+c->extra_delay; q_u[tail%QLEN]=uu; tail++;
                      if (applied < max_delays) delays[applied] = t+c->extra_delay-ts; applied++; }
        else offer(c,K,res,st+1,t,ts,xx,uu);
        if (!r->busy && r->waiting){ r->waiting=0;
          start(c,K,r,r->w_stage,t,r->w_ts,r->w_x,r->w_u); }
      }
      if (!moved) break;
    }
    while (head<tail && q_at[head%QLEN] <= t+1e-9){
      double v=q_u[head%QLEN]; head++;
      u = v > c->umax ? c->umax : v < -c->umax ? -c->umax : v;
    }
    double q=0; for(int i=0;i<4;i++) q += Q[i]*x[i]*x[i];
    J += q + R*u*u;
    double f = c->noise*gauss()/sqrt(c->dt), nx[4];   /* disturbance force */
    for(int i=0;i<4;i++){ nx[i] = Bd[i]*(u+f); for(int j=0;j<4;j++) nx[i]+=Ad[4*i+j]*x[j]; }
    memcpy(x,nx,sizeof x);
    if (fabs(x[2])>c->th_max || fabs(x[0])>c->x_max){ failed=1; k++; break; }
  }
  out[0]=J/k; out[1]=failed; out[2]=applied; out[3]=k*c->dt;
}

/* Normal entry point: unchanged behavior, so all earlier results stay identical. */
void run(const Cfg *c, const double *Ad, const double *Bd, const double *K,
         const double *Q, double R, uint64_t seed, double *out,
         double *delays, int max_delays){
  run_impl(c,Ad,Bd,K,Q,R,seed,out,delays,max_delays,0,1);
}

/* Same run, but also records the pole angle every `stride` steps into `trace`. */
void run_trace(const Cfg *c, const double *Ad, const double *Bd, const double *K,
         const double *Q, double R, uint64_t seed, double *out,
         double *delays, int max_delays, double *trace, int stride){
  run_impl(c,Ad,Bd,K,Q,R,seed,out,delays,max_delays,trace,stride);
}