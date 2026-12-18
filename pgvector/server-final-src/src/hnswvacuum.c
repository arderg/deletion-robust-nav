#include "postgres.h"

#include "access/genam.h"
#include "access/generic_xlog.h"
#include "commands/vacuum.h"
#include "hnsw.h"
#include "nodes/pg_list.h"
#include "storage/bufmgr.h"
#include "storage/lmgr.h"
#include "utils/memutils.h"
#include "utils/rel.h"

#if PG_VERSION_NUM >= 160000
#include "varatt.h"
#endif

#if PG_VERSION_NUM >= 180000
#define vacuum_delay_point() vacuum_delay_point(false)
#endif

/*
 * Check if deletion list contains an element
 */
static bool
DeletingElement(tidhash_hash * deleting, ItemPointer indextid)
{
	return tidhash_lookup(deleting, *indextid) != NULL;
}

/*
 * Remove deleted heap TIDs
 *
 * OK to remove for entry point, since always considered for searches and inserts
 */
static void
RemoveHeapTids(HnswVacuumState * vacuumstate)
{
	BlockNumber blkno = HNSW_HEAD_BLKNO;
	HnswElement highestPoint = &vacuumstate->highestPoint;
	HnswElement fallbackPoint = &vacuumstate->fallbackPoint;
	Relation	index = vacuumstate->index;
	BufferAccessStrategy bas = vacuumstate->bas;
	IndexBulkDeleteResult *stats = vacuumstate->stats;

	/* Store separately since HnswElement level is uint8 */
	int			highestLevel = -1;
	int			fallbackLevel = -1;

	/* Initialize highest point and fallback point */
	highestPoint->blkno = InvalidBlockNumber;
	highestPoint->offno = InvalidOffsetNumber;
	fallbackPoint->blkno = InvalidBlockNumber;
	fallbackPoint->offno = InvalidOffsetNumber;

	while (BlockNumberIsValid(blkno))
	{
		Buffer		buf;
		Page		page;
		GenericXLogState *state;
		OffsetNumber offno;
		OffsetNumber maxoffno;
		bool		updated = false;

		vacuum_delay_point();

		buf = ReadBufferExtended(index, MAIN_FORKNUM, blkno, RBM_NORMAL, bas);
		LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
		state = GenericXLogStart(index);
		page = GenericXLogRegisterBuffer(state, buf, 0);
		maxoffno = PageGetMaxOffsetNumber(page);

		/* Iterate over nodes */
		for (offno = FirstOffsetNumber; offno <= maxoffno; offno = OffsetNumberNext(offno))
		{
			HnswElementTuple etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, offno));
			int			idx = 0;
			bool		itemUpdated = false;

			/* Skip neighbor tuples */
			if (!HnswIsElementTuple(etup))
				continue;

			/*
			 * Skip deleted tuples. It is important they are not added to the
			 * deletion list to avoid false positives in NeedsUpdated and
			 * ConfirmRepaired.
			 */
			if (etup->deleted)
				continue;

			if (ItemPointerIsValid(&etup->heaptids[0]))
			{
				for (int i = 0; i < HNSW_HEAPTIDS; i++)
				{
					/* Stop at first unused */
					if (!ItemPointerIsValid(&etup->heaptids[i]))
						break;

					if (vacuumstate->callback(&etup->heaptids[i], vacuumstate->callback_state))
					{
						itemUpdated = true;
						stats->tuples_removed++;
					}
					else
					{
						/* Move to front of list */
						etup->heaptids[idx++] = etup->heaptids[i];
						stats->num_index_tuples++;
					}
				}

				if (itemUpdated)
				{
					/* Mark rest as invalid */
					for (int i = idx; i < HNSW_HEAPTIDS; i++)
						ItemPointerSetInvalid(&etup->heaptids[i]);

					updated = true;
				}
			}

			if (!ItemPointerIsValid(&etup->heaptids[0]))
			{
				ItemPointerData indextid;
				bool		found;

				/* Add to deletion list */
				ItemPointerSet(&indextid, blkno, offno);

				tidhash_insert(vacuumstate->deleting, indextid, &found);
				Assert(!found);
			}
			else if (etup->level > highestLevel)
			{
				if (BlockNumberIsValid(highestPoint->blkno))
				{
					/* Current highest point becomes fallback */
					fallbackPoint->blkno = highestPoint->blkno;
					fallbackPoint->offno = highestPoint->offno;
					fallbackPoint->level = highestPoint->level;
					fallbackLevel = highestLevel;
				}

				/* Keep track of highest point */
				highestPoint->blkno = blkno;
				highestPoint->offno = offno;
				highestPoint->level = etup->level;
				highestLevel = etup->level;
			}
			else if (etup->level > fallbackLevel)
			{
				/* Keep track of second highest point */
				fallbackPoint->blkno = blkno;
				fallbackPoint->offno = offno;
				fallbackPoint->level = etup->level;
				fallbackLevel = etup->level;
			}
		}

		blkno = HnswPageGetOpaque(page)->nextblkno;

		if (updated)
			GenericXLogFinish(state);
		else
			GenericXLogAbort(state);

		UnlockReleaseBuffer(buf);
	}

#ifdef HNSW_MEMORY
	elog(INFO, "memory: %zu KB", MemoryContextMemAllocated(CurrentMemoryContext, true) / 1024);
#endif
}

/*
 * Check for deleted neighbors
 */
static bool
NeedsUpdated(HnswVacuumState * vacuumstate, HnswElement element)
{
	Relation	index = vacuumstate->index;
	BufferAccessStrategy bas = vacuumstate->bas;
	Buffer		buf;
	Page		page;
	HnswNeighborTuple ntup;
	bool		needsUpdated = false;

	buf = ReadBufferExtended(index, MAIN_FORKNUM, element->neighborPage, RBM_NORMAL, bas);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);
	ntup = (HnswNeighborTuple) PageGetItem(page, PageGetItemId(page, element->neighborOffno));

	Assert(HnswIsNeighborTuple(ntup));

	/* Check neighbors */
	for (int i = 0; i < ntup->count; i++)
	{
		ItemPointer indextid = &ntup->indextids[i];

		if (!ItemPointerIsValid(indextid))
			continue;

		/* Check if in deletion list */
		if (DeletingElement(vacuumstate->deleting, indextid))
		{
			needsUpdated = true;
			break;
		}
	}

	/* Also update if layer 0 is not full */
	/* This could indicate too many candidates being deleted during insert */
	/* There should always be more than zero indextids, but check for safety */
	if (!needsUpdated && ntup->count > 0)
		needsUpdated = !ItemPointerIsValid(&ntup->indextids[ntup->count - 1]);

	UnlockReleaseBuffer(buf);

	return needsUpdated;
}

static long drnav_repaired = 0;
static long drnav_pruned = 0;

/*
 * drnav: number of neighbour slots (all layers) pointing at elements being deleted
 */
static int
DrnavCountDeleted(HnswVacuumState * vacuumstate, HnswElement element)
{
	Buffer		buf;
	Page		page;
	HnswNeighborTuple ntup;
	int			nd = 0;

	buf = ReadBufferExtended(vacuumstate->index, MAIN_FORKNUM, element->neighborPage, RBM_NORMAL, vacuumstate->bas);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);
	ntup = (HnswNeighborTuple) PageGetItem(page, PageGetItemId(page, element->neighborOffno));
	for (int i = 0; i < ntup->count; i++)
	{
		ItemPointer indextid = &ntup->indextids[i];

		if (ItemPointerIsValid(indextid) && DeletingElement(vacuumstate->deleting, indextid))
			nd++;
	}
	UnlockReleaseBuffer(buf);
	return nd;
}

/*
 * drnav: drop links to deleted elements without searching for replacements,
 * compacting each layer so the valid ids stay in front (scans stop at the first
 * invalid slot)
 */
static void
DrnavPrune(HnswVacuumState * vacuumstate, HnswElement element)
{
	Buffer		buf;
	Page		page;
	GenericXLogState *state;
	HnswNeighborTuple ntup;
	int			m = vacuumstate->m;

	buf = ReadBufferExtended(vacuumstate->index, MAIN_FORKNUM, element->neighborPage, RBM_NORMAL, vacuumstate->bas);
	LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
	state = GenericXLogStart(vacuumstate->index);
	page = GenericXLogRegisterBuffer(state, buf, 0);
	ntup = (HnswNeighborTuple) PageGetItem(page, PageGetItemId(page, element->neighborOffno));
	for (int lc = element->level; lc >= 0; lc--)
	{
		int			lm = HnswGetLayerM(m, lc);
		int			start = (element->level - lc) * m;
		int			w = 0;

		for (int i = 0; i < lm; i++)
		{
			ItemPointerData t = ntup->indextids[start + i];

			if (!ItemPointerIsValid(&t) || DeletingElement(vacuumstate->deleting, &t))
				continue;
			ntup->indextids[start + w++] = t;
		}
		for (; w < lm; w++)
			ItemPointerSetInvalid(&ntup->indextids[start + w]);
	}
	GenericXLogFinish(state);
	UnlockReleaseBuffer(buf);
}

/*
 * drnav: read an element tuple; false if it is already deleted
 */
static bool
DrnavReadElement(HnswVacuumState * vacuumstate, ItemPointer tid, HnswQuery * q, double *distance,
				 ItemPointerData *neighbortid, int *level)
{
	Buffer		buf;
	Page		page;
	HnswElementTuple etup;
	bool		ok;

	buf = ReadBufferExtended(vacuumstate->index, MAIN_FORKNUM, ItemPointerGetBlockNumber(tid), RBM_NORMAL, vacuumstate->bas);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);
	etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, ItemPointerGetOffsetNumber(tid)));
	ok = HnswIsElementTuple(etup) && !etup->deleted;
	if (ok)
	{
		if (q != NULL)
			*distance = DatumGetFloat8(FunctionCall2Coll(vacuumstate->support.procinfo, vacuumstate->support.collation,
														 q->value, PointerGetDatum(&etup->data)));
		if (neighbortid != NULL)
			*neighbortid = etup->neighbortid;
		if (level != NULL)
			*level = etup->level;
	}
	UnlockReleaseBuffer(buf);
	return ok;
}

/*
 * drnav: drop links to deleted elements and refill the vacated slots of each layer
 * with the closest surviving neighbours of those deleted elements (no graph search)
 */
static long drnav_filled = 0;

#define DRNAV_FAR 1e300

static void
DrnavPatch(HnswVacuumState * vacuumstate, HnswElement element)
{
	char	   *base = NULL;
	int			m = vacuumstate->m;
	int			total = (element->level + 2) * m;
	ItemPointerData *old = palloc(sizeof(ItemPointerData) * total);
	ItemPointerData *add = palloc(sizeof(ItemPointerData) * total);
	int		   *nadd = palloc0(sizeof(int) * (element->level + 1));
	ItemPointerData self;
	HnswQuery	q;
	Buffer		buf;
	Page		page;
	GenericXLogState *state;
	HnswNeighborTuple ntup;
	int			count;

	ItemPointerSet(&self, element->blkno, element->offno);
	q.value = HnswGetValue(base, element);

	buf = ReadBufferExtended(vacuumstate->index, MAIN_FORKNUM, element->neighborPage, RBM_NORMAL, vacuumstate->bas);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);
	ntup = (HnswNeighborTuple) PageGetItem(page, PageGetItemId(page, element->neighborOffno));
	count = Min(ntup->count, total);
	memcpy(old, ntup->indextids, sizeof(ItemPointerData) * count);
	UnlockReleaseBuffer(buf);

	for (int lc = element->level; lc >= 0; lc--)
	{
		int			lm = HnswGetLayerM(m, lc);
		int			start = (element->level - lc) * m;
		int			nkeep = 0;
		int			ncand = 0;
		int			maxc = lm * lm;
		ItemPointerData *cand;
		double	   *cdist;

		if (start + lm > count)
			continue;
		for (int i = 0; i < lm; i++)
			if (ItemPointerIsValid(&old[start + i]) && !DeletingElement(vacuumstate->deleting, &old[start + i]))
				nkeep++;
		if (nkeep == lm)
			continue;

		cand = palloc(sizeof(ItemPointerData) * maxc);
		cdist = palloc(sizeof(double) * maxc);
		for (int i = 0; i < lm; i++)
		{
			ItemPointer x = &old[start + i];
			ItemPointerData xn;
			int			xlevel;
			int			xstart;
			HnswNeighborTuple xntup;

			if (!ItemPointerIsValid(x) || !DeletingElement(vacuumstate->deleting, x))
				continue;
			if (!DrnavReadElement(vacuumstate, x, NULL, NULL, &xn, &xlevel) || xlevel < lc)
				continue;

			xstart = (xlevel - lc) * m;
			buf = ReadBufferExtended(vacuumstate->index, MAIN_FORKNUM, ItemPointerGetBlockNumber(&xn), RBM_NORMAL, vacuumstate->bas);
			LockBuffer(buf, BUFFER_LOCK_SHARE);
			page = BufferGetPage(buf);
			xntup = (HnswNeighborTuple) PageGetItem(page, PageGetItemId(page, ItemPointerGetOffsetNumber(&xn)));
			for (int j = 0; j < lm && xstart + j < xntup->count && ncand < maxc; j++)
			{
				ItemPointerData t = xntup->indextids[xstart + j];
				bool		dup = false;

				if (!ItemPointerIsValid(&t) || DeletingElement(vacuumstate->deleting, &t) || ItemPointerEquals(&t, &self))
					continue;
				for (int k = 0; k < lm && !dup; k++)
					dup = ItemPointerEquals(&t, &old[start + k]);
				for (int k = 0; k < ncand && !dup; k++)
					dup = ItemPointerEquals(&t, &cand[k]);
				if (!dup)
					cand[ncand++] = t;
			}
			UnlockReleaseBuffer(buf);
		}

		for (int c = 0; c < ncand; c++)
			if (!DrnavReadElement(vacuumstate, &cand[c], &q, &cdist[c], NULL, NULL))
				cdist[c] = DRNAV_FAR;

		/* closest candidates first, as many as there are vacated slots */
		for (int k = 0; k < lm - nkeep && k < ncand; k++)
		{
			int			best = k;

			for (int c = k + 1; c < ncand; c++)
				if (cdist[c] < cdist[best])
					best = c;
			if (cdist[best] == DRNAV_FAR)
				break;
			add[start + k] = cand[best];
			cand[best] = cand[k];
			cdist[best] = cdist[k];
			nadd[lc]++;
		}
	}

	buf = ReadBufferExtended(vacuumstate->index, MAIN_FORKNUM, element->neighborPage, RBM_NORMAL, vacuumstate->bas);
	LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
	state = GenericXLogStart(vacuumstate->index);
	page = GenericXLogRegisterBuffer(state, buf, 0);
	ntup = (HnswNeighborTuple) PageGetItem(page, PageGetItemId(page, element->neighborOffno));
	for (int lc = element->level; lc >= 0; lc--)
	{
		int			lm = HnswGetLayerM(m, lc);
		int			start = (element->level - lc) * m;
		int			w = 0;

		if (start + lm > ntup->count)
			continue;
		for (int i = 0; i < lm; i++)
		{
			ItemPointerData t = ntup->indextids[start + i];

			if (!ItemPointerIsValid(&t) || DeletingElement(vacuumstate->deleting, &t))
				continue;
			ntup->indextids[start + w++] = t;
		}
		for (int k = 0; k < nadd[lc] && w < lm; k++)
		{
			ntup->indextids[start + w++] = add[start + k];
			drnav_filled++;
		}
		for (; w < lm; w++)
			ItemPointerSetInvalid(&ntup->indextids[start + w]);
	}
	GenericXLogFinish(state);
	UnlockReleaseBuffer(buf);
}

static long drnav_local = 0;
static long drnav_fallback = 0;

/*
 * drnav: load an element for the local repair; NULL if already deleted. Elements
 * being deleted by this vacuum come back with heaptidsLength 0.
 */
static HnswElement
DrnavLoadElement(HnswVacuumState * vacuumstate, ItemPointer tid, HnswQuery * q, float *distance)
{
	char	   *base = NULL;
	Buffer		buf;
	Page		page;
	HnswElementTuple etup;
	HnswElement e = NULL;

	buf = ReadBufferExtended(vacuumstate->index, MAIN_FORKNUM, ItemPointerGetBlockNumber(tid), RBM_NORMAL, vacuumstate->bas);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);
	etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, ItemPointerGetOffsetNumber(tid)));
	if (HnswIsElementTuple(etup) && !etup->deleted)
	{
		e = HnswInitElementFromBlock(ItemPointerGetBlockNumber(tid), ItemPointerGetOffsetNumber(tid));
		HnswLoadElementFromTuple(e, etup, true, q != NULL);
		if (q != NULL)
			*distance = DatumGetFloat8(FunctionCall2Coll(vacuumstate->support.procinfo, vacuumstate->support.collation,
														 q->value, HnswGetValue(base, e)));
	}
	UnlockReleaseBuffer(buf);
	return e;
}

/*
 * drnav: add the unseen, surviving tids to the candidate pool
 */
static List *
DrnavAddCandidates(HnswVacuumState * vacuumstate, List *c, List **live, List **dead, ItemPointerData *tids, int n,
				   tidhash_hash * seen, HnswQuery * q)
{
	char	   *base = NULL;

	for (int i = 0; i < n; i++)
	{
		HnswElement e;
		HnswCandidate *hc;
		float		distance;
		bool		found;

		if (!ItemPointerIsValid(&tids[i]))
			continue;
		tidhash_insert(seen, tids[i], &found);
		if (found)
			continue;
		if (DeletingElement(vacuumstate->deleting, &tids[i]))
		{
			if (dead != NULL && (e = DrnavLoadElement(vacuumstate, &tids[i], NULL, NULL)) != NULL)
				*dead = lappend(*dead, e);
			continue;
		}
		e = DrnavLoadElement(vacuumstate, &tids[i], q, &distance);
		if (e == NULL || e->heaptidsLength == 0)
			continue;
		hc = palloc_object(HnswCandidate);
		HnswPtrStore(base, hc->element, e);
		hc->distance = distance;
		c = lappend(c, hc);
		if (live != NULL)
			*live = lappend(*live, e);
	}
	return c;
}

/*
 * drnav: find new neighbours without a graph search. Per layer the pool holds
 * the surviving neighbours, the neighbours of the deleted neighbours and, if
 * hnsw.drnav_expand asks for it, the neighbours of the surviving neighbours;
 * pgvector's own selection then picks from the pool. Returns false (nothing
 * added) when the layer 0 pool is smaller than hnsw.drnav_min_pool, or when
 * less than hnsw.drnav_min_live percent of the deleted neighbours' layer 0
 * links survive (the deletion wiped out the area, so there is little to borrow).
 */
static bool
DrnavFindLocalNeighbors(HnswVacuumState * vacuumstate, HnswElement element)
{
	char	   *base = NULL;
	Relation	index = vacuumstate->index;
	int			m = vacuumstate->m;
	int			total = (element->level + 2) * m;
	ItemPointerData *own = palloc0(sizeof(ItemPointerData) * total);
	ItemPointerData *tids = palloc(sizeof(ItemPointerData) * m * 2);
	List	  **pools = palloc0(sizeof(List *) * (element->level + 1));
	ItemPointerData self;
	HnswQuery	q;
	Buffer		buf;
	Page		page;
	HnswNeighborTuple ntup;
	int			count;
	int			hops = 0;
	int			deadHops = 0;

	ItemPointerSet(&self, element->blkno, element->offno);
	q.value = HnswGetValue(base, element);

	buf = ReadBufferExtended(index, MAIN_FORKNUM, element->neighborPage, RBM_NORMAL, vacuumstate->bas);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);
	ntup = (HnswNeighborTuple) PageGetItem(page, PageGetItemId(page, element->neighborOffno));
	count = Min(ntup->count, total);
	memcpy(own, ntup->indextids, sizeof(ItemPointerData) * count);
	UnlockReleaseBuffer(buf);

	for (int lc = element->level; lc >= 0; lc--)
	{
		int			lm = HnswGetLayerM(m, lc);
		int			start = (element->level - lc) * m;
		tidhash_hash *seen = tidhash_create(CurrentMemoryContext, lm * lm * 2, NULL);
		List	   *c = NIL;
		List	   *live = NIL;
		List	   *dead = NIL;
		ListCell   *lc2;
		bool		found;

		if (start + lm > count)
			continue;
		tidhash_insert(seen, self, &found);
		c = DrnavAddCandidates(vacuumstate, c, &live, &dead, own + start, lm, seen, &q);

		foreach(lc2, dead)
		{
			HnswElement x = lfirst(lc2);

			if (x->level >= lc && HnswLoadNeighborTids(x, tids, index, m, lm, lc))
			{
				/* how much of the deleted neighbour's neighbourhood was deleted with it */
				for (int i = 0; lc == 0 && i < lm; i++)
				{
					if (!ItemPointerIsValid(&tids[i]) || ItemPointerEquals(&tids[i], &self))
						continue;
					hops++;
					if (DeletingElement(vacuumstate->deleting, &tids[i]))
						deadHops++;
				}
				c = DrnavAddCandidates(vacuumstate, c, NULL, NULL, tids, lm, seen, &q);
			}
		}

		if (hnsw_drnav_expand == 2 || (hnsw_drnav_expand == 1 && list_length(c) < lm))
		{
			foreach(lc2, live)
			{
				HnswElement y = lfirst(lc2);

				if (y->level >= lc && HnswLoadNeighborTids(y, tids, index, m, lm, lc))
					c = DrnavAddCandidates(vacuumstate, c, NULL, NULL, tids, lm, seen, &q);
			}
		}

		tidhash_destroy(seen);
		pools[lc] = c;
	}

	if (pools[0] == NIL || list_length(pools[0]) < hnsw_drnav_min_pool)
		return false;
	if (hnsw_drnav_min_live > 0 && hops > 0 && 100 * (hops - deadHops) < hnsw_drnav_min_live * hops)
		return false;

	for (int lc = element->level; lc >= 0; lc--)
	{
		HnswNeighborArray *a = HnswGetNeighbors(base, element, lc);
		List	   *neighbors;
		ListCell   *lc2;

		if (pools[lc] == NIL)
			continue;
		neighbors = DrnavSelectNeighbors(base, pools[lc], HnswGetLayerM(m, lc), &vacuumstate->support);
		foreach(lc2, neighbors)
			a->items[a->length++] = *((HnswCandidate *) lfirst(lc2));
	}
	return true;
}

/*
 * drnav: keep only the neighbours the element did not link to before, so the
 * back-link pass skips links that already existed
 */
static void
DrnavKeepNewLinks(HnswElement element, ItemPointerData *old, int count, int m)
{
	char	   *base = NULL;

	for (int lc = element->level; lc >= 0; lc--)
	{
		HnswNeighborArray *a = HnswGetNeighbors(base, element, lc);
		int			lm = HnswGetLayerM(m, lc);
		int			start = (element->level - lc) * m;
		int			w = 0;

		for (int i = 0; i < a->length; i++)
		{
			HnswElement e = HnswPtrAccess(base, a->items[i].element);
			bool		known = false;

			for (int k = 0; k < lm && start + k < count && !known; k++)
				known = ItemPointerIsValid(&old[start + k]) &&
					ItemPointerGetBlockNumber(&old[start + k]) == e->blkno &&
					ItemPointerGetOffsetNumber(&old[start + k]) == e->offno;
			if (!known)
				a->items[w++] = a->items[i];
		}
		a->length = w;
	}
}

/*
 * Repair graph for a single element
 */
static void
RepairGraphElement(HnswVacuumState * vacuumstate, HnswElement element, HnswElement entryPoint)
{
	Relation	index = vacuumstate->index;
	HnswSupport *support = &vacuumstate->support;
	Buffer		buf;
	Page		page;
	GenericXLogState *state;
	int			m = vacuumstate->m;
	int			efConstruction = hnsw_drnav_repair_ef > 0 ? hnsw_drnav_repair_ef : vacuumstate->efConstruction;
	BufferAccessStrategy bas = vacuumstate->bas;
	HnswNeighborTuple ntup = vacuumstate->ntup;
	Size		ntupSize = HNSW_NEIGHBOR_TUPLE_SIZE(element->level, m);
	char	   *base = NULL;
	ItemPointerData *drnavOld = NULL;
	int			drnavOldCount = 0;

	/* Skip if element is entry point */
	if (entryPoint != NULL && element->blkno == entryPoint->blkno && element->offno == entryPoint->offno)
		return;

	/* Init fields */
	HnswInitNeighbors(base, element, m, NULL);
	element->heaptidsLength = 0;

	/* Find neighbors for element, skipping itself */
	if (hnsw_drnav_repair >= 5 && DrnavFindLocalNeighbors(vacuumstate, element))
		drnav_local++;
	else
	{
		if (hnsw_drnav_repair >= 5)
		{
			HnswInitNeighbors(base, element, m, NULL);
			drnav_fallback++;
		}
		HnswFindElementNeighbors(base, element, entryPoint, index, support, m, efConstruction, true);
	}

	/* Zero memory for each element */
	MemSet(ntup, 0, HNSW_TUPLE_ALLOC_SIZE);

	/* Update neighbor tuple */
	/* Do this before getting page to minimize locking */
	HnswSetNeighborTuple(base, ntup, element, m);

	/* Get neighbor page */
	buf = ReadBufferExtended(index, MAIN_FORKNUM, element->neighborPage, RBM_NORMAL, bas);
	LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
	state = GenericXLogStart(index);
	page = GenericXLogRegisterBuffer(state, buf, 0);

	if (hnsw_drnav_backlinks == 2)
	{
		HnswNeighborTuple oldtup = (HnswNeighborTuple) PageGetItem(page, PageGetItemId(page, element->neighborOffno));

		drnavOldCount = Min(oldtup->count, (element->level + 2) * m);
		drnavOld = palloc(sizeof(ItemPointerData) * Max(drnavOldCount, 1));
		memcpy(drnavOld, oldtup->indextids, sizeof(ItemPointerData) * drnavOldCount);
	}

	if (hnsw_drnav_addonly)
	{
		HnswNeighborTuple oldtup = (HnswNeighborTuple) PageGetItem(page, PageGetItemId(page, element->neighborOffno));
		int			ocount = Min(oldtup->count, ntup->count);
		ItemPointerData *merged = palloc(sizeof(ItemPointerData) * Max(ntup->count, 1));
		ItemPointerData self;

		ItemPointerSet(&self, element->blkno, element->offno);
		if (drnavOld == NULL)
		{
			drnavOldCount = ocount;
			drnavOld = palloc(sizeof(ItemPointerData) * Max(ocount, 1));
			memcpy(drnavOld, oldtup->indextids, sizeof(ItemPointerData) * ocount);
		}
		memcpy(merged, ntup->indextids, sizeof(ItemPointerData) * ntup->count);
		for (int lc = element->level; lc >= 0; lc--)
		{
			int			lm = HnswGetLayerM(m, lc);
			int			start = (element->level - lc) * m;
			int			w = 0;

			if (start + lm > ocount)
				continue;
			for (int i = 0; i < lm; i++)
			{
				ItemPointerData t = oldtup->indextids[start + i];

				if (ItemPointerIsValid(&t) && !DeletingElement(vacuumstate->deleting, &t))
					merged[start + w++] = t;
			}
			for (int i = 0; i < lm && w < lm; i++)
			{
				ItemPointerData t = ntup->indextids[start + i];
				bool		dup = !ItemPointerIsValid(&t) || ItemPointerEquals(&t, &self);

				for (int k = 0; k < w && !dup; k++)
					dup = ItemPointerEquals(&t, &merged[start + k]);
				if (!dup)
					merged[start + w++] = t;
			}
			for (; w < lm; w++)
				ItemPointerSetInvalid(&merged[start + w]);
		}
		memcpy(ntup->indextids, merged, sizeof(ItemPointerData) * ntup->count);
	}

	/* Overwrite tuple */
	if (!PageIndexTupleOverwrite(page, element->neighborOffno, (Item) ntup, ntupSize))
		elog(ERROR, "failed to add index item to \"%s\"", RelationGetRelationName(index));

	/* Commit */
	GenericXLogFinish(state);
	UnlockReleaseBuffer(buf);

	/* Update neighbors */
	if (drnavOld != NULL)
		DrnavKeepNewLinks(element, drnavOld, drnavOldCount, m);
	if (hnsw_drnav_backlinks)
		HnswUpdateNeighborsOnDisk(index, support, element, m, false);
}

/*
 * Repair graph entry point
 */
static void
RepairGraphEntryPoint(HnswVacuumState * vacuumstate)
{
	Relation	index = vacuumstate->index;
	HnswSupport *support = &vacuumstate->support;
	HnswElement highestPoint = &vacuumstate->highestPoint;
	HnswElement entryPoint;
	MemoryContext oldCtx = MemoryContextSwitchTo(vacuumstate->tmpCtx);

	if (!BlockNumberIsValid(highestPoint->blkno))
		highestPoint = NULL;

	/*
	 * Repair graph for highest non-entry point. Highest point may be outdated
	 * due to inserts that happen during and after RemoveHeapTids.
	 */
	if (highestPoint != NULL)
	{
		/* Get a shared lock */
		LockPage(index, HNSW_UPDATE_LOCK, ShareLock);

		/* Get latest entry point */
		entryPoint = HnswGetEntryPoint(index);

		/* Use fallback point if highest point is entry point */
		if (entryPoint != NULL && entryPoint->blkno == highestPoint->blkno && entryPoint->offno == highestPoint->offno)
		{
			highestPoint = &vacuumstate->fallbackPoint;

			if (!BlockNumberIsValid(highestPoint->blkno))
				highestPoint = NULL;
		}

		if (highestPoint != NULL)
		{
			/* Load element */
			HnswLoadElement(highestPoint, NULL, NULL, index, support, true, NULL);

			/* Repair if needed */
			if (NeedsUpdated(vacuumstate, highestPoint))
				RepairGraphElement(vacuumstate, highestPoint, entryPoint);
		}

		/* Release lock */
		UnlockPage(index, HNSW_UPDATE_LOCK, ShareLock);
	}

	/* Prevent concurrent inserts when possibly updating entry point */
	LockPage(index, HNSW_UPDATE_LOCK, ExclusiveLock);

	/* Get latest entry point */
	entryPoint = HnswGetEntryPoint(index);

	if (entryPoint != NULL)
	{
		ItemPointerData epData;

		ItemPointerSet(&epData, entryPoint->blkno, entryPoint->offno);

		if (DeletingElement(vacuumstate->deleting, &epData))
		{
			/*
			 * Replace the entry point with the highest point. If highest
			 * point is outdated and empty, the entry point will be empty
			 * until an element is repaired.
			 */
			HnswUpdateMetaPage(index, HNSW_UPDATE_ENTRY_ALWAYS, highestPoint, InvalidBlockNumber, MAIN_FORKNUM, false);
		}
		else
		{
			/*
			 * Repair the entry point with the highest point. If highest point
			 * is outdated, this can remove connections at higher levels in
			 * the graph until they are repaired, but this should be fine.
			 */
			HnswLoadElement(entryPoint, NULL, NULL, index, support, true, NULL);

			if (NeedsUpdated(vacuumstate, entryPoint))
			{
				/* Reset neighbors from previous update */
				if (highestPoint != NULL)
					HnswPtrStore((char *) NULL, highestPoint->neighbors, (HnswNeighborArrayPtr *) NULL);

				RepairGraphElement(vacuumstate, entryPoint, highestPoint);
			}
		}
	}

	/* Release lock */
	UnlockPage(index, HNSW_UPDATE_LOCK, ExclusiveLock);

	/* Reset memory context */
	MemoryContextSwitchTo(oldCtx);
	MemoryContextReset(vacuumstate->tmpCtx);
}

/*
 * drnav: set the ledger flag of an element tuple (WAL-logged)
 */
static void
DrnavSetLedger(HnswVacuumState * vacuumstate, BlockNumber blkno, OffsetNumber offno, uint16 value)
{
	Buffer		buf;
	Page		page;
	GenericXLogState *state;
	HnswElementTuple etup;

	buf = ReadBufferExtended(vacuumstate->index, MAIN_FORKNUM, blkno, RBM_NORMAL, vacuumstate->bas);
	LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
	state = GenericXLogStart(vacuumstate->index);
	page = GenericXLogRegisterBuffer(state, buf, 0);
	etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, offno));
	if (HnswIsElementTuple(etup) && !etup->deleted)
		etup->unused = value;
	GenericXLogFinish(state);
	UnlockReleaseBuffer(buf);
}

typedef struct DrnavItem
{
	BlockNumber blkno;
	OffsetNumber offno;
	bool		isnew;
	bool		ledger;
	uint32		count;
}			DrnavItem;

static int
DrnavItemCmp(const void *a, const void *b)
{
	const DrnavItem *x = a;
	const DrnavItem *y = b;

	if (x->count != y->count)
		return x->count > y->count ? -1 : 1;
	if (x->blkno != y->blkno)
		return x->blkno < y->blkno ? -1 : 1;
	return x->offno < y->offno ? -1 : (x->offno > y->offno ? 1 : 0);
}

static int
DrnavItemBlkCmp(const void *a, const void *b)
{
	const DrnavItem *x = a;
	const DrnavItem *y = b;

	if (x->blkno != y->blkno)
		return x->blkno < y->blkno ? -1 : 1;
	return x->offno < y->offno ? -1 : (x->offno > y->offno ? 1 : 0);
}

/*
 * drnav: load one element (with its vector) for repair; NULL if gone
 */
static HnswElement
DrnavLoadForRepair(HnswVacuumState * vacuumstate, BlockNumber blkno, OffsetNumber offno)
{
	Buffer		buf;
	Page		page;
	HnswElementTuple etup;
	HnswElement element = NULL;

	buf = ReadBufferExtended(vacuumstate->index, MAIN_FORKNUM, blkno, RBM_NORMAL, vacuumstate->bas);
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	page = BufferGetPage(buf);
	etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, offno));
	if (HnswIsElementTuple(etup) && !etup->deleted && ItemPointerIsValid(&etup->heaptids[0]))
	{
		element = HnswInitElementFromBlock(blkno, offno);
		HnswLoadElementFromTuple(element, etup, false, true);
	}
	UnlockReleaseBuffer(buf);
	return element;
}

/*
 * drnav: pay-as-you-go repair. Pass 1 lists newly damaged elements and the
 * ledger with their note counts; pass 2 repairs the most-noted within the
 * budget and cuts (and flags) the rest of the new damage.
 */
static void
DrnavPaygRepairGraph(HnswVacuumState * vacuumstate)
{
	Relation	index = vacuumstate->index;
	BlockNumber blkno = HNSW_HEAD_BLKNO;
	int			cap = 1024;
	int			n = 0;
	int			nnew = 0;
	int			nled = 0;
	int			budget;
	int			upgraded = 0;
	int			upnew = 0;
	int			cut = 0;
	long		noted = 0;
	DrnavItem  *items = palloc(sizeof(DrnavItem) * cap);

	while (BlockNumberIsValid(blkno))
	{
		Buffer		buf;
		Page		page;
		OffsetNumber maxoffno;
		List	   *elements = NIL;
		List	   *flags = NIL;
		List	   *counts = NIL;
		ListCell   *lc2,
				   *lc3,
				   *lc4;
		MemoryContext oldCtx;

		vacuum_delay_point();
		oldCtx = MemoryContextSwitchTo(vacuumstate->tmpCtx);

		buf = ReadBufferExtended(index, MAIN_FORKNUM, blkno, RBM_NORMAL, vacuumstate->bas);
		LockBuffer(buf, BUFFER_LOCK_SHARE);
		page = BufferGetPage(buf);
		maxoffno = PageGetMaxOffsetNumber(page);
		for (OffsetNumber offno = FirstOffsetNumber; offno <= maxoffno; offno = OffsetNumberNext(offno))
		{
			HnswElementTuple etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, offno));
			HnswElement element;

			uint32		cnt;

			if (!HnswIsElementTuple(etup))
				continue;
			/* every element's notes are taken (cleared) here, this index's only */
			cnt = DrnavTakeNote(index, blkno, offno, hnsw_drnav_payg_decay);
			if (etup->deleted || !ItemPointerIsValid(&etup->heaptids[0]))
				continue;
			element = HnswInitElementFromBlock(blkno, offno);
			HnswLoadElementFromTuple(element, etup, false, false);
			elements = lappend(elements, element);
			flags = lappend_int(flags, etup->unused == DRNAV_LEDGER_FLAG);
			counts = lappend_int(counts, (int) Min(cnt, (uint32) PG_INT32_MAX));
		}
		blkno = HnswPageGetOpaque(page)->nextblkno;
		UnlockReleaseBuffer(buf);

		forthree(lc2, elements, lc3, flags, lc4, counts)
		{
			HnswElement element = (HnswElement) lfirst(lc2);
			bool		led = lfirst_int(lc3);
			bool		isnew = NeedsUpdated(vacuumstate, element);

			if (!isnew && !led)
				continue;
			if (n == cap)
			{
				MemoryContextSwitchTo(oldCtx);
				cap *= 2;
				items = repalloc(items, sizeof(DrnavItem) * cap);
				MemoryContextSwitchTo(vacuumstate->tmpCtx);
			}
			items[n].blkno = element->blkno;
			items[n].offno = element->offno;
			items[n].isnew = isnew;
			items[n].ledger = led;
			items[n].count = hnsw_drnav_payg_random ? (uint32) random() : (uint32) lfirst_int(lc4);
			if (items[n].count > 0)
				noted++;
			nnew += isnew;
			nled += led;
			n++;
		}
		MemoryContextSwitchTo(oldCtx);
		MemoryContextReset(vacuumstate->tmpCtx);
	}

	qsort(items, n, sizeof(DrnavItem), DrnavItemCmp);
	budget = (int) (((long) nnew * hnsw_drnav_payg + 99) / 100);
	if (hnsw_drnav_payg_blockorder)
	{
		int			k = Min(budget, n);

		/* same chosen set, visited in page order: repairs first, then cuts */
		qsort(items, k, sizeof(DrnavItem), DrnavItemBlkCmp);
		qsort(items + k, n - k, sizeof(DrnavItem), DrnavItemBlkCmp);
	}

	for (int i = 0; i < n; i++)
	{
		MemoryContext oldCtx = MemoryContextSwitchTo(vacuumstate->tmpCtx);
		DrnavItem  *it = &items[i];

		if (i % 64 == 0)
			vacuum_delay_point();

		if (upgraded < budget)
		{
			HnswElement element = DrnavLoadForRepair(vacuumstate, it->blkno, it->offno);

			if (element != NULL)
			{
				HnswElement entryPoint;
				LOCKMODE	lockmode = ShareLock;

				LockPage(index, HNSW_UPDATE_LOCK, lockmode);
				entryPoint = HnswGetEntryPoint(index);
				if (entryPoint == NULL || element->level > entryPoint->level)
				{
					UnlockPage(index, HNSW_UPDATE_LOCK, lockmode);
					lockmode = ExclusiveLock;
					LockPage(index, HNSW_UPDATE_LOCK, lockmode);
					entryPoint = HnswGetEntryPoint(index);
				}
				RepairGraphElement(vacuumstate, element, entryPoint);
				if (entryPoint == NULL || element->level > entryPoint->level)
					HnswUpdateMetaPage(index, HNSW_UPDATE_ENTRY_GREATER, element, InvalidBlockNumber, MAIN_FORKNUM, false);
				UnlockPage(index, HNSW_UPDATE_LOCK, lockmode);
				if (it->ledger)
					DrnavSetLedger(vacuumstate, it->blkno, it->offno, 0);
				upgraded++;
				upnew += it->isnew;
			}
		}
		else if (it->isnew)
		{
			HnswElement element = HnswInitElementFromBlock(it->blkno, it->offno);
			Buffer		buf = ReadBufferExtended(index, MAIN_FORKNUM, it->blkno, RBM_NORMAL, vacuumstate->bas);
			Page		page;
			HnswElementTuple etup;
			bool		ok;

			LockBuffer(buf, BUFFER_LOCK_SHARE);
			page = BufferGetPage(buf);
			etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, it->offno));
			ok = HnswIsElementTuple(etup) && !etup->deleted;
			if (ok)
				HnswLoadElementFromTuple(element, etup, false, false);
			UnlockReleaseBuffer(buf);
			if (ok)
			{
				DrnavPrune(vacuumstate, element);
				if (!it->ledger)
					DrnavSetLedger(vacuumstate, it->blkno, it->offno, DRNAV_LEDGER_FLAG);
				cut++;
			}
		}
		MemoryContextSwitchTo(oldCtx);
		MemoryContextReset(vacuumstate->tmpCtx);
	}

	elog(INFO, "drnav payg: new %d ledger %d noted %ld budget %d upgraded %d (new %d) cut %d (payg %d, policy %d, addonly %d, notes %s)",
		 nnew, nled, noted, budget, upgraded, upnew, cut, hnsw_drnav_payg, hnsw_drnav_repair, hnsw_drnav_addonly,
		 DrnavNotesReady() ? "shared" : "unavailable");
	pfree(items);
}

/*
 * Repair graph for all elements
 */
static void
RepairGraph(HnswVacuumState * vacuumstate)
{
	Relation	index = vacuumstate->index;
	BufferAccessStrategy bas = vacuumstate->bas;
	BlockNumber blkno = HNSW_HEAD_BLKNO;

	/*
	 * Wait for inserts to complete. Inserts before this point may have
	 * neighbors about to be deleted. Inserts after this point will not.
	 */
	LockPage(index, HNSW_UPDATE_LOCK, ExclusiveLock);
	UnlockPage(index, HNSW_UPDATE_LOCK, ExclusiveLock);

	drnav_repaired = drnav_pruned = drnav_filled = drnav_local = drnav_fallback = 0;

	/* Repair entry point first */
	drnav_in_vacuum = true;
	RepairGraphEntryPoint(vacuumstate);

	if (hnsw_drnav_payg > 0)
	{
		DrnavPaygRepairGraph(vacuumstate);
		drnav_in_vacuum = false;
		return;
	}

	while (BlockNumberIsValid(blkno))
	{
		Buffer		buf;
		Page		page;
		OffsetNumber offno;
		OffsetNumber maxoffno;
		List	   *elements = NIL;
		ListCell   *lc2;
		MemoryContext oldCtx;

		vacuum_delay_point();

		oldCtx = MemoryContextSwitchTo(vacuumstate->tmpCtx);

		buf = ReadBufferExtended(index, MAIN_FORKNUM, blkno, RBM_NORMAL, bas);
		LockBuffer(buf, BUFFER_LOCK_SHARE);
		page = BufferGetPage(buf);
		maxoffno = PageGetMaxOffsetNumber(page);

		/* Load items into memory to minimize locking */
		for (offno = FirstOffsetNumber; offno <= maxoffno; offno = OffsetNumberNext(offno))
		{
			HnswElementTuple etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, offno));
			HnswElement element;

			/* Skip neighbor tuples */
			if (!HnswIsElementTuple(etup))
				continue;

			/* Skip deleted tuples */
			if (etup->deleted)
				continue;

			/* Skip updating neighbors if being deleted */
			if (!ItemPointerIsValid(&etup->heaptids[0]))
				continue;

			/* Create an element */
			element = HnswInitElementFromBlock(blkno, offno);
			HnswLoadElementFromTuple(element, etup, false, true);

			elements = lappend(elements, element);
		}

		blkno = HnswPageGetOpaque(page)->nextblkno;

		UnlockReleaseBuffer(buf);

		/* Update neighbor pages */
		foreach(lc2, elements)
		{
			HnswElement element = (HnswElement) lfirst(lc2);
			HnswElement entryPoint;
			LOCKMODE	lockmode = ShareLock;

			/* Check if any neighbors point to deleted values */
			if (!NeedsUpdated(vacuumstate, element))
				continue;

			if (hnsw_drnav_repair != 1 && hnsw_drnav_repair != 5 &&
				(hnsw_drnav_repair == 0 || hnsw_drnav_repair == 3 ||
				 DrnavCountDeleted(vacuumstate, element) < hnsw_drnav_repair_min))
			{
				if (hnsw_drnav_repair == 3 || hnsw_drnav_repair == 4 || hnsw_drnav_repair == 7)
					DrnavPatch(vacuumstate, element);
				else
					DrnavPrune(vacuumstate, element);
				drnav_pruned++;
				continue;
			}
			drnav_repaired++;

			/* Get a shared lock */
			LockPage(index, HNSW_UPDATE_LOCK, lockmode);

			/* Refresh entry point for each element */
			entryPoint = HnswGetEntryPoint(index);

			/* Prevent concurrent inserts when likely updating entry point */
			if (entryPoint == NULL || element->level > entryPoint->level)
			{
				/* Release shared lock */
				UnlockPage(index, HNSW_UPDATE_LOCK, lockmode);

				/* Get exclusive lock */
				lockmode = ExclusiveLock;
				LockPage(index, HNSW_UPDATE_LOCK, lockmode);

				/* Get latest entry point after lock is acquired */
				entryPoint = HnswGetEntryPoint(index);
			}

			/* Repair connections */
			RepairGraphElement(vacuumstate, element, entryPoint);

			/*
			 * Update metapage if needed. Should only happen if entry point
			 * was replaced and highest point was outdated.
			 */
			if (entryPoint == NULL || element->level > entryPoint->level)
				HnswUpdateMetaPage(index, HNSW_UPDATE_ENTRY_GREATER, element, InvalidBlockNumber, MAIN_FORKNUM, false);

			/* Release lock */
			UnlockPage(index, HNSW_UPDATE_LOCK, lockmode);
		}

		/* Reset memory context */
		MemoryContextSwitchTo(oldCtx);
		MemoryContextReset(vacuumstate->tmpCtx);

#ifdef HNSW_VACUUM_PROGRESS
		if (!BlockNumberIsValid(blkno) || (blkno - HNSW_HEAD_BLKNO) % 1000 == 0)
		{
			BlockNumber totalBlocks = RelationGetNumberOfBlocks(index);
			BlockNumber currentBlocks = BlockNumberIsValid(blkno) ? blkno : totalBlocks;

			elog(INFO, "hnsw vacuum progress: %.1f%%", 100.0 * currentBlocks / totalBlocks);
		}
#endif
	}
}

/*
 * Confirm graph was repaired
 */
static void
ConfirmRepaired(HnswVacuumState * vacuumstate)
{
	BlockNumber blkno = HNSW_HEAD_BLKNO;
	Relation	index = vacuumstate->index;
	BufferAccessStrategy bas = vacuumstate->bas;

	while (BlockNumberIsValid(blkno))
	{
		Buffer		buf;
		Page		page;
		OffsetNumber offno;
		OffsetNumber maxoffno;

		vacuum_delay_point();

		buf = ReadBufferExtended(index, MAIN_FORKNUM, blkno, RBM_NORMAL, bas);
		LockBuffer(buf, BUFFER_LOCK_SHARE);
		page = BufferGetPage(buf);
		maxoffno = PageGetMaxOffsetNumber(page);

		/* Iterate over nodes */
		for (offno = FirstOffsetNumber; offno <= maxoffno; offno = OffsetNumberNext(offno))
		{
			HnswElementTuple etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, offno));
			HnswNeighborTuple ntup;
			Buffer		nbuf;
			Page		npage;
			BlockNumber neighborPage;
			OffsetNumber neighborOffno;

			/* Skip neighbor tuples */
			if (!HnswIsElementTuple(etup))
				continue;

			/* Skip deleted tuples */
			if (etup->deleted)
				continue;

			/* Skip if being deleted */
			if (!ItemPointerIsValid(&etup->heaptids[0]))
				continue;

			/* Get neighbor page */
			neighborPage = ItemPointerGetBlockNumber(&etup->neighbortid);
			neighborOffno = ItemPointerGetOffsetNumber(&etup->neighbortid);

			if (neighborPage == blkno)
			{
				nbuf = buf;
				npage = page;
			}
			else
			{
				nbuf = ReadBufferExtended(index, MAIN_FORKNUM, neighborPage, RBM_NORMAL, bas);
				LockBuffer(nbuf, BUFFER_LOCK_SHARE);
				npage = BufferGetPage(nbuf);
			}

			ntup = (HnswNeighborTuple) PageGetItem(npage, PageGetItemId(npage, neighborOffno));

			/* Check neighbors */
			for (int i = 0; i < ntup->count; i++)
			{
				ItemPointer indextid = &ntup->indextids[i];

				if (!ItemPointerIsValid(indextid))
					continue;

				/* Check if in deletion list */
				if (DeletingElement(vacuumstate->deleting, indextid))
					elog(ERROR, "hnsw graph not repaired");
			}

			if (nbuf != buf)
				UnlockReleaseBuffer(nbuf);
		}

		blkno = HnswPageGetOpaque(page)->nextblkno;

		UnlockReleaseBuffer(buf);
	}
}

/*
 * Mark items as deleted
 */
static void
MarkDeleted(HnswVacuumState * vacuumstate)
{
	BlockNumber blkno = HNSW_HEAD_BLKNO;
	BlockNumber insertPage = InvalidBlockNumber;
	Relation	index = vacuumstate->index;
	BufferAccessStrategy bas = vacuumstate->bas;

	/*
	 * Wait for inserts and index scans to complete. Inserts and scans before
	 * this point may visit tuples about to be deleted. Inserts and scans
	 * after this point will not, since the graph has been repaired.
	 */
	LockPage(index, HNSW_UPDATE_LOCK, ExclusiveLock);
	UnlockPage(index, HNSW_UPDATE_LOCK, ExclusiveLock);

	ConfirmRepaired(vacuumstate);

	LockPage(index, HNSW_SCAN_LOCK, ExclusiveLock);
	UnlockPage(index, HNSW_SCAN_LOCK, ExclusiveLock);

	while (BlockNumberIsValid(blkno))
	{
		Buffer		buf;
		Page		page;
		GenericXLogState *state;
		OffsetNumber offno;
		OffsetNumber maxoffno;

		vacuum_delay_point();

		buf = ReadBufferExtended(index, MAIN_FORKNUM, blkno, RBM_NORMAL, bas);

		/*
		 * ambulkdelete cannot delete entries from pages that are pinned by
		 * other backends
		 *
		 * https://www.postgresql.org/docs/current/index-locking.html
		 */
		LockBufferForCleanup(buf);

		state = GenericXLogStart(index);
		page = GenericXLogRegisterBuffer(state, buf, 0);
		maxoffno = PageGetMaxOffsetNumber(page);

		/* Update element and neighbors together */
		for (offno = FirstOffsetNumber; offno <= maxoffno; offno = OffsetNumberNext(offno))
		{
			HnswElementTuple etup = (HnswElementTuple) PageGetItem(page, PageGetItemId(page, offno));
			HnswNeighborTuple ntup;
			Buffer		nbuf;
			Page		npage;
			BlockNumber neighborPage;
			OffsetNumber neighborOffno;

			/* Skip neighbor tuples */
			if (!HnswIsElementTuple(etup))
				continue;

			/* Skip deleted tuples */
			if (etup->deleted)
			{
				/* Set to first free page */
				if (!BlockNumberIsValid(insertPage))
					insertPage = blkno;

				continue;
			}

			/* Skip live tuples */
			if (ItemPointerIsValid(&etup->heaptids[0]))
				continue;

			/* Get neighbor page */
			neighborPage = ItemPointerGetBlockNumber(&etup->neighbortid);
			neighborOffno = ItemPointerGetOffsetNumber(&etup->neighbortid);

			if (neighborPage == blkno)
			{
				nbuf = buf;
				npage = page;
			}
			else
			{
				nbuf = ReadBufferExtended(index, MAIN_FORKNUM, neighborPage, RBM_NORMAL, bas);
				LockBuffer(nbuf, BUFFER_LOCK_EXCLUSIVE);
				npage = GenericXLogRegisterBuffer(state, nbuf, 0);
			}

			ntup = (HnswNeighborTuple) PageGetItem(npage, PageGetItemId(npage, neighborOffno));

			/* Overwrite element */
			/* Use memset instead of MemSet to keep clang-tidy happy */
			etup->deleted = 1;
			memset(&etup->data, 0, VARSIZE_ANY(&etup->data));

			/* Overwrite neighbors */
			for (int i = 0; i < ntup->count; i++)
				ItemPointerSetInvalid(&ntup->indextids[i]);

			/* Increment version */
			/* This is used to avoid incorrect reads for iterative scans */
			/* Reserve some bits for future use */
			etup->version++;
			if (etup->version > 15)
				etup->version = 1;
			ntup->version = etup->version;

			/*
			 * We modified the tuples in place, no need to call
			 * PageIndexTupleOverwrite
			 */

			/* Commit */
			GenericXLogFinish(state);
			if (nbuf != buf)
				UnlockReleaseBuffer(nbuf);

			/* Set to first free page */
			if (!BlockNumberIsValid(insertPage))
				insertPage = blkno;

			/* Prepare new xlog */
			state = GenericXLogStart(index);
			page = GenericXLogRegisterBuffer(state, buf, 0);
		}

		blkno = HnswPageGetOpaque(page)->nextblkno;

		GenericXLogAbort(state);
		UnlockReleaseBuffer(buf);
	}

	/* Update insert page last, after everything has been marked as deleted */
	HnswUpdateMetaPage(index, 0, NULL, insertPage, MAIN_FORKNUM, false);
}

/*
 * Initialize the vacuum state
 */
static void
InitVacuumState(HnswVacuumState * vacuumstate, IndexVacuumInfo *info, IndexBulkDeleteResult *stats, IndexBulkDeleteCallback callback, void *callback_state)
{
	Relation	index = info->index;

	if (stats == NULL)
		stats = palloc0_object(IndexBulkDeleteResult);

	vacuumstate->index = index;
	vacuumstate->stats = stats;
	vacuumstate->callback = callback;
	vacuumstate->callback_state = callback_state;
	vacuumstate->efConstruction = HnswGetEfConstruction(index);
	vacuumstate->bas = GetAccessStrategy(BAS_BULKREAD);
	vacuumstate->ntup = palloc0(HNSW_TUPLE_ALLOC_SIZE);
	vacuumstate->tmpCtx = AllocSetContextCreate(CurrentMemoryContext,
												"Hnsw vacuum temporary context",
												ALLOCSET_DEFAULT_SIZES);

	HnswInitSupport(&vacuumstate->support, index);

	/* Get m from metapage */
	HnswGetMetaPageInfo(index, &vacuumstate->m, NULL, NULL);

	/* Create hash table */
	vacuumstate->deleting = tidhash_create(CurrentMemoryContext, 256, NULL);
}

/*
 * Free resources
 */
static void
FreeVacuumState(HnswVacuumState * vacuumstate)
{
	tidhash_destroy(vacuumstate->deleting);
	FreeAccessStrategy(vacuumstate->bas);
	pfree(vacuumstate->ntup);
	MemoryContextDelete(vacuumstate->tmpCtx);
}

/*
 * Bulk delete tuples from the index
 */
IndexBulkDeleteResult *
hnswbulkdelete(IndexVacuumInfo *info, IndexBulkDeleteResult *stats,
			   IndexBulkDeleteCallback callback, void *callback_state)
{
	HnswVacuumState vacuumstate;

	InitVacuumState(&vacuumstate, info, stats, callback, callback_state);

	/* Pass 1: Remove heap TIDs */
	HnswBench("RemoveHeapTids", RemoveHeapTids(&vacuumstate));

	/* Pass 2: Repair graph */
	HnswBench("RepairGraph", RepairGraph(&vacuumstate));
	drnav_in_vacuum = false;
	elog(INFO, "drnav: repaired %ld pruned %ld filled %ld (policy %d, min %d, ef %d, backlinks %d) local %ld fallback %ld (expand %d, min_pool %d, min_live %d)", drnav_repaired, drnav_pruned, drnav_filled, hnsw_drnav_repair, hnsw_drnav_repair_min, hnsw_drnav_repair_ef, hnsw_drnav_backlinks, drnav_local, drnav_fallback, hnsw_drnav_expand, hnsw_drnav_min_pool, hnsw_drnav_min_live);

	/* Passes 3 and 4: Confirm repaired and mark as deleted */
	HnswBench("MarkDeleted", MarkDeleted(&vacuumstate));

	FreeVacuumState(&vacuumstate);

	return vacuumstate.stats;
}

/*
 * Clean up after a VACUUM operation
 */
IndexBulkDeleteResult *
hnswvacuumcleanup(IndexVacuumInfo *info, IndexBulkDeleteResult *stats)
{
	Relation	rel = info->index;

	if (info->analyze_only)
		return stats;

	/* stats is NULL if ambulkdelete not called */
	/* OK to return NULL if index not changed */
	if (stats == NULL)
		return NULL;

	stats->num_pages = RelationGetNumberOfBlocks(rel);

	return stats;
}
