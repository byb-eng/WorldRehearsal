// CPU depth rasterizer: pixel centers at integer coordinates (OpenCV K).
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdint>
struct V { double x,y,z; };
static V mix(V a,V b,double t) { return {a.x+t*(b.x-a.x),a.y+t*(b.y-a.y),a.z+t*(b.z-a.z)}; }
static void triangle(V a,V b,V c,const double* K,int w,int h,float* out) {
    V p[3]={a,b,c}; double x[3],y[3],iz[3];
    for(int i=0;i<3;i++) {
        x[i]=(K[0]*p[i].x+K[1]*p[i].y+K[2]*p[i].z)/p[i].z;
        y[i]=(K[3]*p[i].x+K[4]*p[i].y+K[5]*p[i].z)/p[i].z;
        iz[i]=1/p[i].z;
        if(!std::isfinite(x[i]) || !std::isfinite(y[i])) return;
    }
    double den=(y[1]-y[2])*(x[0]-x[2])+(x[2]-x[1])*(y[0]-y[2]);
    if(std::abs(den)<1e-12) return;
    double xmin=std::max(0.,std::min({x[0],x[1],x[2]}));
    double xmax=std::min(double(w-1),std::max({x[0],x[1],x[2]}));
    double ymin=std::max(0.,std::min({y[0],y[1],y[2]}));
    double ymax=std::min(double(h-1),std::max({y[0],y[1],y[2]}));
    if(xmin>xmax || ymin>ymax) return;
    for(int v=int(std::ceil(ymin));v<=int(std::floor(ymax));v++) {
        for(int u=int(std::ceil(xmin));u<=int(std::floor(xmax));u++) {
            double l0=((y[1]-y[2])*(u-x[2])+(x[2]-x[1])*(v-y[2]))/den;
            double l1=((y[2]-y[0])*(u-x[2])+(x[0]-x[2])*(v-y[2]))/den;
            double l2=1-l0-l1;
            if(l0 < -1e-8 || l1 < -1e-8 || l2 < -1e-8) continue;
            double invz=l0*iz[0]+l1*iz[1]+l2*iz[2];
            if(invz>0) { float z=float(1/invz); auto &old=out[v*w+u]; if(z<old) old=z; }
        }
    }
}
extern "C" void raster_depth(const double* xyz,const int32_t* faces,int nfaces,
                             const double* K,int w,int h,double near_z,float* out) {
    std::fill(out,out+w*h,std::numeric_limits<float>::infinity());
    for(int f=0;f<nfaces;f++) {
        V p[3];
        for(int j=0;j<3;j++) { auto i=faces[3*f+j]*3; p[j]={xyz[i],xyz[i+1],xyz[i+2]}; }
        V u={p[1].x-p[0].x,p[1].y-p[0].y,p[1].z-p[0].z};
        V v={p[2].x-p[0].x,p[2].y-p[0].y,p[2].z-p[0].z};
        V n={u.y*v.z-u.z*v.y,u.z*v.x-u.x*v.z,u.x*v.y-u.y*v.x};
        // Faces point toward the original observing camera; omit unseen backs.
        if(n.x*p[0].x+n.y*p[0].y+n.z*p[0].z >= 0) continue;
        V clipped[4]; int count=0;
        for(int j=0;j<3;j++) {
            V a=p[j],b=p[(j+1)%3]; bool ain=a.z>=near_z,bin=b.z>=near_z;
            if(ain) clipped[count++]=a;
            if(ain!=bin) clipped[count++]=mix(a,b,(near_z-a.z)/(b.z-a.z));
        }
        for(int j=1;j+1<count;j++) triangle(clipped[0],clipped[j],clipped[j+1],K,w,h,out);
    }
}
