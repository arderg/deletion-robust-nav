import re, sys
src = sys.argv[1]
def sub(path, old, new, count=1):
    s = open(path).read()
    assert s.count(old) >= 1, (path, old[:60])
    s = s.replace(old, new, count)
    open(path, "w").write(s)

# GUCs
sub(f"{src}/hnsw.h", "extern int\thnsw_ef_search;",
    "extern int\thnsw_ef_search;\nextern int\thnsw_drnav_repair;\nextern int\thnsw_drnav_repair_min;\n"
    "extern int\thnsw_drnav_repair_ef;\nextern int\thnsw_drnav_backlinks;")
sub(f"{src}/hnsw.c", "int\t\t\thnsw_ef_search;",
    "int\t\t\thnsw_ef_search;\nint\t\t\thnsw_drnav_repair = 1;\nint\t\t\thnsw_drnav_repair_min = 1;\n"
    "int\t\t\thnsw_drnav_repair_ef = 0;\nint\t\t\thnsw_drnav_backlinks = 1;")
sub(f"{src}/hnsw.c", '\tDefineCustomEnumVariable("hnsw.iterative_scan"',
    '\tDefineCustomIntVariable("hnsw.drnav_repair", "VACUUM repair policy (drnav experiment)",\n'
    '\t\t\t\t\t\t\t"0 = drop deleted links only, 1 = stock repair, 2 = repair if >= hnsw.drnav_repair_min '
    'neighbours deleted else drop, 3 = 2-hop patch, 4 = repair if >= min else 2-hop patch",\n'
    '\t\t\t\t\t\t\t&hnsw_drnav_repair, 1, 0, 4, PGC_USERSET, 0, NULL, NULL, NULL);\n'
    '\tDefineCustomIntVariable("hnsw.drnav_repair_min", "Threshold for hnsw.drnav_repair = 2 and 4",\n'
    '\t\t\t\t\t\t\tNULL, &hnsw_drnav_repair_min, 1, 1, 1000, PGC_USERSET, 0, NULL, NULL, NULL);\n'
    '\tDefineCustomIntVariable("hnsw.drnav_repair_ef", "ef of VACUUM repair searches (0 = ef_construction)",\n'
    '\t\t\t\t\t\t\tNULL, &hnsw_drnav_repair_ef, 0, 0, 1000, PGC_USERSET, 0, NULL, NULL, NULL);\n'
    '\tDefineCustomIntVariable("hnsw.drnav_backlinks", "VACUUM repair also updates the new neighbours (stock = 1)",\n'
    '\t\t\t\t\t\t\tNULL, &hnsw_drnav_backlinks, 1, 0, 1, PGC_USERSET, 0, NULL, NULL, NULL);\n\n'
    '\tDefineCustomEnumVariable("hnsw.iterative_scan"')

V = f"{src}/hnswvacuum.c"
helpers = r'''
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

/*
 * Repair graph for a single element
 */'''
sub(V, "\n/*\n * Repair graph for a single element\n */", helpers)
sub(V, """			if (!NeedsUpdated(vacuumstate, element))
				continue;
""", """			if (!NeedsUpdated(vacuumstate, element))
				continue;

			if (hnsw_drnav_repair != 1 &&
				(hnsw_drnav_repair == 0 || hnsw_drnav_repair == 3 ||
				 DrnavCountDeleted(vacuumstate, element) < hnsw_drnav_repair_min))
			{
				if (hnsw_drnav_repair >= 3)
					DrnavPatch(vacuumstate, element);
				else
					DrnavPrune(vacuumstate, element);
				drnav_pruned++;
				continue;
			}
			drnav_repaired++;
""")
sub(V, "\tint\t\t\tefConstruction = vacuumstate->efConstruction;",
    "\tint\t\t\tefConstruction = hnsw_drnav_repair_ef > 0 ? hnsw_drnav_repair_ef : vacuumstate->efConstruction;")
sub(V, """	/* Update neighbors */
	HnswUpdateNeighborsOnDisk(index, support, element, m, false);
}""", """	/* Update neighbors */
	if (hnsw_drnav_backlinks)
		HnswUpdateNeighborsOnDisk(index, support, element, m, false);
}""")
sub(V, """	/* Repair entry point first */
	RepairGraphEntryPoint(vacuumstate);
""", """	drnav_repaired = drnav_pruned = drnav_filled = 0;

	/* Repair entry point first */
	RepairGraphEntryPoint(vacuumstate);
""")
sub(V, 'HnswBench("RepairGraph", RepairGraph(&vacuumstate));',
    'HnswBench("RepairGraph", RepairGraph(&vacuumstate));\n\telog(INFO, "drnav: repaired %ld pruned %ld filled %ld (policy %d, min %d, ef %d, backlinks %d)", drnav_repaired, drnav_pruned, drnav_filled, hnsw_drnav_repair, hnsw_drnav_repair_min, hnsw_drnav_repair_ef, hnsw_drnav_backlinks);')
print("patched")
