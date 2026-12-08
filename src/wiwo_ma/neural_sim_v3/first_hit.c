/* Closest-hit queries on the exact tree used for segment visibility. */
#include "../neural_sim_v2/visibility.c"
#include <float.h>

static double entrance(const Node *node, const double *p, const double *d, double far) {
    double near = 0;
    for (int axis = 0; axis < 3; ++axis) {
        if (fabs(d[axis]) < 1e-15) {
            if (p[axis] < node->low[axis] || p[axis] > node->high[axis]) return DBL_MAX;
        } else {
            const double a = (node->low[axis] - p[axis]) / d[axis];
            const double b = (node->high[axis] - p[axis]) / d[axis];
            near = fmax(near, fmin(a, b));
            far = fmin(far, fmax(a, b));
            if (near > far) return DBL_MAX;
        }
    }
    return near;
}

static double triangle_fraction(const double *p, const double *d, const double *tri) {
    double a[3], b[3], from[3], cross_db[3], cross_fa[3];
    for (int axis = 0; axis < 3; ++axis) {
        a[axis] = tri[axis + 3] - tri[axis];
        b[axis] = tri[axis + 6] - tri[axis];
        from[axis] = p[axis] - tri[axis];
    }
    cross(d, b, cross_db);
    const double det = dot(a, cross_db);
    if (fabs(det) <= 1e-12) return DBL_MAX;
    const double u = dot(from, cross_db) / det;
    if (u < -1e-9 || u > 1 + 2e-9) return DBL_MAX;
    cross(from, a, cross_fa);
    const double v = dot(d, cross_fa) / det;
    if (v < -1e-9 || u + v > 1 + 1e-9) return DBL_MAX;
    return dot(b, cross_fa) / det;
}

int nwif_first_hit(const Node *nodes, int node_count, const int32_t *indices,
                   const double *triangles, const double *start, const double *end,
                   int count, int32_t *ids, double *fractions) {
    for (int ray = 0; ray < count; ++ray) {
        ids[ray] = -1;
        fractions[ray] = 1;
        if (!node_count) continue;
        const double *p = start + 3 * ray;
        double d[3];
        for (int axis = 0; axis < 3; ++axis) d[axis] = end[3 * ray + axis] - p[axis];
        const double margin = 2e-5 / fmax(sqrt(dot(d, d)), 2e-5);
        int stack[96], size = 1;
        stack[0] = 0;
        double best = 1 - margin;
        while (size) {
            const Node *node = nodes + stack[--size];
            if (entrance(node, p, d, best) == DBL_MAX) continue;
            if (node->count) {
                for (int i = 0; i < node->count; ++i) {
                    const int32_t id = indices[node->first + i];
                    const double t = triangle_fraction(p, d, triangles + 9 * (size_t)id);
                    if (t > margin && (t < best || (t == best && ids[ray] >= 0 && id < ids[ray]))) {
                        best = t;
                        ids[ray] = id;
                    }
                }
            } else {
                const double left = entrance(nodes + node->left, p, d, best);
                const double right = entrance(nodes + node->right, p, d, best);
                if (size + 2 > 96) return 1;
                if (left <= right) {
                    if (right != DBL_MAX) stack[size++] = node->right;
                    if (left != DBL_MAX) stack[size++] = node->left;
                } else {
                    if (left != DBL_MAX) stack[size++] = node->left;
                    if (right != DBL_MAX) stack[size++] = node->right;
                }
            }
        }
        if (ids[ray] >= 0) fractions[ray] = best;
    }
    return 0;
}
