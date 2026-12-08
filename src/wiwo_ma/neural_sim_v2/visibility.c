/* Open segment visibility on the same static median-split tree as V1. */
#include <math.h>
#include <stdint.h>
#include <stddef.h>

typedef struct {
    double low[3], high[3];
    int32_t left, right, first, count;
} Node;

static double dot(const double a[3], const double b[3]) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

static void cross(const double a[3], const double b[3], double out[3]) {
    out[0]=a[1]*b[2]-a[2]*b[1];
    out[1]=a[2]*b[0]-a[0]*b[2];
    out[2]=a[0]*b[1]-a[1]*b[0];
}

static int bounds(const Node *node, const double origin[3], const double direction[3]) {
    double near=0, far=1;
    for (int d=0;d<3;d++) {
        if (fabs(direction[d])<1e-15) {
            if (origin[d]<node->low[d] || origin[d]>node->high[d]) return 0;
        } else {
            double a=(node->low[d]-origin[d])/direction[d];
            double b=(node->high[d]-origin[d])/direction[d];
            near=fmax(near,fmin(a,b));
            far=fmin(far,fmax(a,b));
            if (near>far) return 0;
        }
    }
    return 1;
}

static int triangle_hit(const double a[3], const double b[3], const double *tri, double margin) {
    double e1[3],e2[3],p[3],d[3],q[3];
    for (int j=0;j<3;j++) {
        e1[j]=tri[j+3]-tri[j];
        e2[j]=tri[j+6]-tri[j];
        d[j]=a[j]-tri[j];
    }
    cross(b,e2,p);
    const double det=dot(e1,p);
    if (fabs(det)<=1e-12) return 0;
    const double u=dot(d,p)/det;
    if (u < -1e-9 || u > 1+2e-9) return 0;
    cross(d,e1,q);
    const double v=dot(b,q)/det;
    if (v < -1e-9 || u+v > 1+1e-9) return 0;
    const double t=dot(e2,q)/det;
    return t>margin && t<1-margin;
}

int nwif_segments(const Node *nodes,int node_count,const int32_t *indices,
                  const double *triangles,const double *start,const double *end,
                  int count,uint8_t *out) {
    for (int ray=0;ray<count;ray++) {
        out[ray]=0;
        if (!node_count) continue;
        const double *origin=start+3*ray;
        double direction[3];
        for (int d=0;d<3;d++) direction[d]=end[3*ray+d]-origin[d];
        const double margin=2e-5/fmax(sqrt(dot(direction,direction)),2e-5);
        int stack[96],size=1;
        stack[0]=0;
        while (size && !out[ray]) {
            const Node *node=nodes+stack[--size];
            if (!bounds(node,origin,direction)) continue;
            if (node->count) {
                for (int i=0;i<node->count;i++) {
                    if (triangle_hit(origin,direction,triangles+9*(size_t)indices[node->first+i],margin)) {
                        out[ray]=1;
                        break;
                    }
                }
            } else {
                if (size+2>96) return 1;
                stack[size++]=node->left;
                stack[size++]=node->right;
            }
        }
    }
    return 0;
}
