
#include <vtkh/filters/SamplingPartition.hpp>
#include <vtkh/vtkh.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>

#ifdef VTKH_PARALLEL
#include <mpi.h>
#endif

namespace vtkh
{
namespace detail
{

namespace
{

bool BoundsIntersect(const double *a, const double *b)
{
  return a[0] <= b[1] && a[1] >= b[0] &&
         a[2] <= b[3] && a[3] >= b[2] &&
         a[4] <= b[5] && a[5] >= b[4];
}

bool BoundsContain(const double *bounds, const double *pt)
{
  return pt[0] >= bounds[0] && pt[0] <= bounds[1] &&
         pt[1] >= bounds[2] && pt[1] <= bounds[3] &&
         pt[2] >= bounds[4] && pt[2] <= bounds[5];
}

void SumIntArrayAcrossAllProcessors(const int *in_vals, int *out_vals, int num_vals)
{
#ifdef VTKH_PARALLEL
  MPI_Comm mpi_comm = MPI_Comm_f2c(vtkh::GetMPICommHandle());
  MPI_Allreduce(in_vals, out_vals, num_vals, MPI_INT, MPI_SUM, mpi_comm);
#else
  std::copy(in_vals, in_vals + num_vals, out_vals);
#endif
}

int SamplingParallelSize()
{
#ifdef VTKH_PARALLEL
  MPI_Comm mpi_comm = MPI_Comm_f2c(vtkh::GetMPICommHandle());
  int size;
  MPI_Comm_size(mpi_comm, &size);
  return size;
#else
  return 1;
#endif
}

//from visit avtPosCMFEAlgorithm.C
typedef enum
{
    X_AXIS,
    Y_AXIS,
    Z_AXIS
} Axis;

//from visit avtPosCMFEAlgorithm.C
const int npivots = 5;
class SPBoundary
{
   public:
                      SPBoundary(const double *, int, Axis);
                     ~SPBoundary() {;};

     const double    *GetBoundary() { return bounds; };
     bool             AttemptSplit(SPBoundary *&, SPBoundary *&);
     bool             IsDone(void) { return isDone; };
     bool             IsLeaf(void) { return (numProcs == 1); };
     void             AddCell(const double *);
     void             AddPoint(const double *);
     void             AddRGrid(const double *, const double *, const double *,
                               int, int, int);
     static void      SetIs2D(bool b) { is2D = b; };
     static void      PrepareSplitQuery(SPBoundary **, int);

   protected:
     double           bounds[6];
     double           pivots[npivots];
     int              numCells[npivots+1];
     int              numProcs;
     int              nAttempts;
     Axis             axis;
     bool             isDone;
     static bool      is2D;
};

//from visit avtPosCMFEAlgorithm.C
bool SPBoundary::is2D = false;

//from visit avtPosCMFEAlgorithm.C
SPBoundary::SPBoundary(const double *b, int n, Axis a)
{
    int  i;

    for (i = 0 ; i < 6 ; i++)
        bounds[i] = b[i];
    numProcs = n;
    axis = a;
    isDone = (numProcs == 1);
    nAttempts = 0;

    //
    // Set up the pivots.
    //
    int index = 0;
    if (axis == Y_AXIS)
        index = 2;
    else if (axis == Z_AXIS)
        index = 4;
    double min = bounds[index];
    double max = bounds[index+1];
    double step = (max-min) / (npivots+1);
    for (i = 0 ; i < npivots ; i++)
    {
        pivots[i] = min + (i+1)*step;
    }
    for (i = 0 ; i < npivots+1 ; i++)
        numCells[i] = 0;
}

//from visit avtPosCMFEAlgorithm.C
void
SPBoundary::PrepareSplitQuery(SPBoundary **b_list, int listSize)
{
    int   i, j;
    int   idx;

    int  num_vals = listSize*(npivots+1);
    int *in_vals = new int[num_vals];
    idx = 0;
    for (i = 0 ; i < listSize ; i++)
        for (j = 0 ; j < npivots+1 ; j++)
            in_vals[idx++] = b_list[i]->numCells[j];

    int *out_vals = new int[num_vals];
    SumIntArrayAcrossAllProcessors(in_vals, out_vals, num_vals);

    idx = 0;
    for (i = 0 ; i < listSize ; i++)
        for (j = 0 ; j < npivots+1 ; j++)
            b_list[i]->numCells[j] = out_vals[idx++];

    delete [] in_vals;
    delete [] out_vals;
}

//from visit avtPosCMFEAlgorithm.C
void
SPBoundary::AddPoint(const double *pt)
{
    double p = (axis == X_AXIS ? pt[0] : axis == Y_AXIS ? pt[1] : pt[2]);
    for (int i = 0 ; i < npivots ; i++)
        if (p < pivots[i])
        {
            numCells[i]++;
            return;
        }
    numCells[npivots]++;
}

//from visit avtPosCMFEAlgorithm.C
void
SPBoundary::AddRGrid(const double *x, const double *y, const double *z, int nX,
                   int nY, int nZ)
{
    //
    // Start by narrowing the total rgrid down to just the portion that is
    // relevant to this boundary.
    //
    int xStart = 0;
    while (x[xStart] < bounds[0] && xStart < nX)
        xStart++;
    int xEnd = nX-1;
    while (x[xEnd] > bounds[1] && xEnd > 0)
        xEnd--;
    int yStart = 0;
    while (y[yStart] < bounds[2] && yStart < nY)
        yStart++;
    int yEnd = nY-1;
    while (y[yEnd] > bounds[3] && yEnd > 0)
        yEnd--;
    int zStart = 0;
    while (z[zStart] < bounds[4] && zStart < nZ)
        zStart++;
    int zEnd = nZ-1;
    while (z[zEnd] > bounds[5] && zEnd > 0)
        zEnd--;

    const double*arr  = NULL;
    int          arrStart = 0;
    int          arrEnd   = 0;
    int          slab     = 0;

    switch (axis)
    {
      case X_AXIS:
        arr  = x;
        arrStart = xStart;
        arrEnd   = xEnd;
        slab = (yEnd-yStart+1)*(zEnd-zStart+1);
        break;
      case Y_AXIS:
        arr  = y;
        arrStart = yStart;
        arrEnd   = yEnd;
        slab = (xEnd-xStart+1)*(zEnd-zStart+1);
        break;
      case Z_AXIS:
        arr  = z;
        arrStart = zStart;
        arrEnd   = zEnd;
        slab = (xEnd-xStart+1)*(yEnd-yStart+1);
        break;
    }

    int curIdx = arrStart;
    for (int i = 0 ; i < npivots ; i++)
        while (curIdx <= arrEnd && arr[curIdx] < pivots[i])
        {
            curIdx++;
            numCells[i] += slab;
        }
    while (curIdx <= arrEnd)
    {
        curIdx++;
        numCells[npivots] += slab;
    }
}

//from visit avtPosCMFEAlgorithm.C
bool
SPBoundary::AttemptSplit(SPBoundary *&b1, SPBoundary *&b2)
{
    int  i;

    int numProcs1 = numProcs/2;
    int numProcs2 = numProcs-numProcs1;

    int totalCells = 0;
    for (i = 0 ; i < npivots+1 ; i++)
        totalCells += numCells[i];

    if (totalCells == 0)
    {
        // Should never happen...
        std::cerr << "Error condition occurred when making boundaries" << std::endl;
        isDone = true;
        return false;
    }

    int cellsSoFar = 0;
    double amtSeen[npivots];
    for (i = 0 ; i < npivots ; i++)
    {
        cellsSoFar += numCells[i];
        amtSeen[i] = cellsSoFar / ((double) totalCells);
    }

    double proportion = ((double) numProcs1) / ((double) numProcs);
    double closest  = fabs(proportion - amtSeen[0]); // == proportion
    int    closestI = 0;
    for (i = 1 ; i < npivots ; i++)
    {
        double diff = fabs(proportion - amtSeen[i]);
        if (diff < closest)
        {
            closest  = diff;
            closestI = i;
        }
    }

    nAttempts++;
    if (closest < 0.02 || nAttempts > 3)
    {
        double b_tmp[6];
        for (i = 0 ; i < 6 ; i++)
            b_tmp[i] = bounds[i];
        if (axis == X_AXIS)
        {
            b_tmp[1] = pivots[closestI];
            b1 = new SPBoundary(b_tmp, numProcs1, Y_AXIS);
            b_tmp[0] = pivots[closestI];
            b_tmp[1] = bounds[1];
            b2 = new SPBoundary(b_tmp, numProcs2, Y_AXIS);
        }
        else if (axis == Y_AXIS)
        {
            Axis next_axis = (is2D ? X_AXIS : Z_AXIS);
            b_tmp[3] = pivots[closestI];
            b1 = new SPBoundary(b_tmp, numProcs1, next_axis);
            b_tmp[2] = pivots[closestI];
            b_tmp[3] = bounds[3];
            b2 = new SPBoundary(b_tmp, numProcs2, next_axis);
        }
        else
        {
            b_tmp[5] = pivots[closestI];
            b1 = new SPBoundary(b_tmp, numProcs1, X_AXIS);
            b_tmp[4] = pivots[closestI];
            b_tmp[5] = bounds[5];
            b2 = new SPBoundary(b_tmp, numProcs2, X_AXIS);
        }
        isDone = true;
    }
    else
    {
        //
        // Set up the pivots.  We are going to reset the pivot positions to be
        // in between the two closest pivots.
        //
        int firstBigger = -1;
        int amtSeen = 0;
        for (i = 0 ; i < npivots+1 ; i++)
        {
            amtSeen += numCells[i];
            double soFar = ((double) amtSeen) / ((double) totalCells);
            if (soFar > proportion)
            {
                firstBigger = i;
                break;
            }
        }

        double min, max;

        if (firstBigger <= 0)
        {
            min = pivots[0] - (pivots[1] - pivots[0]);
            max = pivots[0];
        }
        else if (firstBigger >= npivots)
        {
            min = pivots[npivots-1];
            max = pivots[npivots-1] + (pivots[1] - pivots[0]);
        }
        else
        {
            min = pivots[firstBigger-1];
            max = pivots[firstBigger];
        }
        double step = (max-min) / (npivots+1);
        for (i = 0 ; i < npivots ; i++)
            pivots[i] = min + (i+1)*step;
        for (i = 0 ; i < npivots+1 ; i++)
            numCells[i] = 0;

        return false;
    }

    return true;
}

} // anonymous namespace

SpatialPartition::SpatialPartition() = default;
SpatialPartition::~SpatialPartition() = default;

// Adapted from VisIt avtPosCMFEAlgorithm::SpatialPartition::CreatePartition.
// DesiredPoints/FastLookupGrouping and avtIntervalTree are replaced by the
// Viskores arguments and direct axis-aligned-bound queries.
void
SpatialPartition::CreatePartition(const std::vector<SamplingPoint> &desiredPoints,
                                  const std::vector<SamplingRectilinearGrid> &desiredRGrids,
                                  const std::vector<SamplingPoint> &cellCenters,
                                  double *bounds)
{
    m_boundaries.clear();

    bool is2D = (bounds[4] == bounds[5]);
    SPBoundary::SetIs2D(is2D);
    int nProcs = SamplingParallelSize();
    SPBoundary **b_list = new SPBoundary*[2*nProcs];
    double dbounds[6];
    dbounds[0] = bounds[0];
    dbounds[1] = bounds[1];
    dbounds[2] = bounds[2];
    dbounds[3] = bounds[3];
    dbounds[4] = bounds[4];
    dbounds[5] = bounds[5];
    if (is2D)
    {
        dbounds[4] -= 1.;
        dbounds[5] += 1.;
    }
    b_list[0] = new SPBoundary(dbounds, nProcs, X_AXIS);
    int listSize = 1;
    int *bin_lookup = new int[2*nProcs];
    bool keepGoing = (nProcs > 1);
    while (keepGoing)
    {
        int nBins = 0;
        for (int i = 0 ; i < listSize ; i++)
            if (!(b_list[i]->IsDone()))
            {
                bin_lookup[nBins] = i;
                nBins++;
            }

        for (const SamplingPoint &point : desiredPoints)
        {
            double pt[3] = { point[0], point[1], point[2] };
            for (int j = 0 ; j < nBins ; j++)
            {
                SPBoundary *b = b_list[bin_lookup[j]];
                if (BoundsContain(b->GetBoundary(), pt))
                    b->AddPoint(pt);
            }
        }

        for (const SamplingRectilinearGrid &grid : desiredRGrids)
        {
            double gridBounds[6] = { grid.x.front(), grid.x.back(),
                                     grid.y.front(), grid.y.back(),
                                     grid.z.front(), grid.z.back() };
            for (int j = 0 ; j < nBins ; j++)
            {
                SPBoundary *b = b_list[bin_lookup[j]];
                if (BoundsIntersect(b->GetBoundary(), gridBounds))
                    b->AddRGrid(grid.x.data(), grid.y.data(), grid.z.data(),
                                static_cast<int>(grid.x.size()),
                                static_cast<int>(grid.y.size()),
                                static_cast<int>(grid.z.size()));
            }
        }

        for (const SamplingPoint &center : cellCenters)
        {
            double pt[3] = { center[0], center[1], center[2] };
            for (int j = 0 ; j < nBins ; j++)
            {
                SPBoundary *b = b_list[bin_lookup[j]];
                if (BoundsContain(b->GetBoundary(), pt))
                    b->AddPoint(pt);
            }
        }

        SPBoundary::PrepareSplitQuery(b_list, listSize);
        int numAtStartOfLoop = listSize;
        for (int i = 0 ; i < numAtStartOfLoop ; i++)
        {
            if (b_list[i]->IsDone())
                continue;
            SPBoundary *b1, *b2;
            if (b_list[i]->AttemptSplit(b1, b2))
            {
                b_list[listSize++] = b1;
                b_list[listSize++] = b2;
            }
        }

        keepGoing = false;
        for (int i = 0 ; i < listSize ; i++)
            if (!(b_list[i]->IsDone()))
                keepGoing = true;
    }

    for (int i = 0 ; i < listSize ; i++)
    {
        if (b_list[i]->IsLeaf())
        {
            std::array<double, 6> boundary;
            const double *b = b_list[i]->GetBoundary();
            std::copy(b, b + 6, boundary.begin());
            m_boundaries.push_back(boundary);
        }
    }

    for (int i = 0 ; i < listSize ; i++)
        delete b_list[i];
    delete [] b_list;
    delete [] bin_lookup;
}

int
SpatialPartition::GetProcessor(const double *pt) const
{
  // Leaf bounds are closed so donor-bound queries can conservatively return
  // both sides of a split. Point ownership must be unique, however. Leaves
  // are stored low child before high child, so searching in reverse gives an
  // exact split-plane point to the high child (the documented half-open rule).
  for (size_t i = m_boundaries.size(); i > 0; --i)
    if (BoundsContain(m_boundaries[i - 1].data(), pt))
      return static_cast<int>(i - 1);
  return -1;
}

int
SpatialPartition::GetProcessorForBounds(const double *bounds) const
{
  std::vector<int> list;
  GetProcessorList(bounds, list);
  if (list.empty())
    return -2;
  if (list.size() > 1)
    return -1;
  return list[0];
}

void
SpatialPartition::GetProcessorList(const double *bounds, std::vector<int> &list) const
{
  list.clear();
  for (size_t i = 0; i < m_boundaries.size(); ++i)
    if (BoundsIntersect(m_boundaries[i].data(), bounds))
      list.push_back(static_cast<int>(i));
}

void
SpatialPartition::GetProcessorBoundaries(const double *bounds,
                                         std::vector<int> &list,
                                         std::vector<double> &db) const
{
  GetProcessorList(bounds, list);
  db.resize(list.size() * 6);
  for (size_t i = 0; i < list.size(); ++i)
    std::copy(m_boundaries[list[i]].begin(),
              m_boundaries[list[i]].end(),
              db.begin() + static_cast<std::ptrdiff_t>(6 * i));
}

const std::vector<std::array<double, 6>> &
SpatialPartition::GetBoundaries() const
{
  return m_boundaries;
}

}
}
