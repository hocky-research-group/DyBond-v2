#ifndef _DYBOND_ORDER_H_
#define _DYBOND_ORDER_H_

// The order in which a sweep visits candidate pairs, shared by the CPU and GPU paths.

#include <hoomd/HOOMDMath.h>

namespace hoomd
    {
#ifdef __HIPCC__
#define DYBOND_HOSTDEVICE __host__ __device__
#else
#define DYBOND_HOSTDEVICE
#endif

//! Whether a candidate pair is visited after a site's release in the sweep order
/*! A sweep visits pairs in the order (priority, lower tag, higher tag). A site freed by a
    break this sweep may bond only to a pair that comes after the broken pair in that order,
    so ties in priority are settled by the tags exactly as when accepted pairs are claimed.
    \param priority the candidate pair's priority
    \param lo the candidate pair's lower tag
    \param hi the candidate pair's higher tag
    \param release_priority the priority of the pair that freed the site
    \param site the tag of the site the candidate pair touches
    \param release_partner the site's former partner, or 0xffffffff if the site was not
           freed this sweep, in which case every pair follows
*/
DYBOND_HOSTDEVICE inline bool pair_follows_release(Scalar priority,
                                                   unsigned int lo,
                                                   unsigned int hi,
                                                   Scalar release_priority,
                                                   unsigned int site,
                                                   unsigned int release_partner)
    {
    if (release_partner == 0xffffffff)
        {
        return true;
        }
    unsigned int release_lo = site < release_partner ? site : release_partner;
    unsigned int release_hi = site < release_partner ? release_partner : site;
    if (priority != release_priority)
        {
        return priority > release_priority;
        }
    if (lo != release_lo)
        {
        return lo > release_lo;
        }
    return hi > release_hi;
    }

    } // end namespace hoomd

#endif // _DYBOND_ORDER_H_
