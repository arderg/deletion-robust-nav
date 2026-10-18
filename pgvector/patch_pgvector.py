import re, sys
src = sys.argv[1]
def sub(path, old, new, count=1):
    s = open(path).read()
    assert s.count(old) >= 1, (path, old[:60])
    s = s.replace(old, new, count)
    open(path, "w").write(s)

# GUCs
sub(f"{src}/hnsw.h", "extern int\thnsw_ef_search;",
    "extern int\thnsw_ef_search;\nextern int\thnsw_drnav_repair;\nextern int\thnsw_drnav_repair_min;")
sub(f"{src}/hnsw.c", "int\t\t\thnsw_ef_search;",
    "int\t\t\thnsw_ef_search;\nint\t\t\thnsw_drnav_repair = 1;\nint\t\t\thnsw_drnav_repair_min = 1;")
sub(f"{src}/hnsw.c", '\tDefineCustomEnumVariable("hnsw.iterative_scan"',
    '\tDefineCustomIntVariable("hnsw.drnav_repair", "VACUUM repair policy (drnav experiment)",\n'
    '\t\t\t\t\t\t\t"0 = drop deleted links only, 1 = stock repair, 2 = repair if >= hnsw.drnav_repair_min neighbours deleted",\n'
    '\t\t\t\t\t\t\t&hnsw_drnav_repair, 1, 0, 2, PGC_USERSET, 0, NULL, NULL, NULL);\n'
    '\tDefineCustomIntVariable("hnsw.drnav_repair_min", "Threshold for hnsw.drnav_repair = 2",\n'
    '\t\t\t\t\t\t\tNULL, &hnsw_drnav_repair_min, 1, 1, 1000, PGC_USERSET, 0, NULL, NULL, NULL);\n\n'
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
 * Repair graph for a single element
 */'''
sub(V, "\n/*\n * Repair graph for a single element\n */", helpers)
sub(V, """			if (!NeedsUpdated(vacuumstate, element))
				continue;
""", """			if (!NeedsUpdated(vacuumstate, element))
				continue;

			if (hnsw_drnav_repair != 1 &&
				(hnsw_drnav_repair == 0 || DrnavCountDeleted(vacuumstate, element) < hnsw_drnav_repair_min))
			{
				DrnavPrune(vacuumstate, element);
				drnav_pruned++;
				continue;
			}
			drnav_repaired++;
""")
sub(V, """	/* Repair entry point first */
	RepairGraphEntryPoint(vacuumstate);
""", """	drnav_repaired = drnav_pruned = 0;

	/* Repair entry point first */
	RepairGraphEntryPoint(vacuumstate);
""")
sub(V, 'HnswBench("RepairGraph", RepairGraph(&vacuumstate));',
    'HnswBench("RepairGraph", RepairGraph(&vacuumstate));\n\telog(INFO, "drnav: repaired %ld pruned %ld (policy %d, min %d)", drnav_repaired, drnav_pruned, hnsw_drnav_repair, hnsw_drnav_repair_min);')
print("patched")
