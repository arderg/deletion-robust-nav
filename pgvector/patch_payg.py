"""Pay-as-you-go VACUUM repair for pgvector HNSW (apply after patch_pgvector.py).

Pieces:
  notes    searches and inserts add 1 to a shared-memory counter for every layer-0 element they
           expand (a hashed counter array, needs shared_preload_libraries = 'vector';
           hnsw.drnav_notes = on). Reads stay reads: no page is written, no WAL, no lock.
  ledger   a flag in the element tuple's spare 16 bits: "cut, not yet repaired".
  VACUUM   with hnsw.drnav_payg = P > 0: pass 1 lists the newly damaged elements and the
           ledger with their note counts; the hottest P% (of the newly damaged count) are
           repaired (hnsw.drnav_repair picks how: 1 = search, 5 = local/borrow), newly damaged
           ones while the deleted neighbours' links are still readable; the rest of the new
           damage is cut and flagged. Then the counters are cleared (or halved).
  add-only hnsw.drnav_addonly = on: a repair keeps the surviving links and only fills free slots.
"""
import sys

src = sys.argv[1]


def sub(path, old, new, count=1):
    s = open(path).read()
    assert s.count(old) >= 1, (path, old[:70])
    s = s.replace(old, new, count)
    open(path, "w").write(s)


H, C, U, V = (f"{src}/{f}" for f in ("hnsw.h", "hnsw.c", "hnswutils.c", "hnswvacuum.c"))

# ---------------------------------------------------------------- declarations
sub(H, "extern int\thnsw_drnav_repair;",
    "extern int\thnsw_drnav_repair;\nextern bool hnsw_drnav_notes;\nextern int\thnsw_drnav_payg;\n"
    "extern bool hnsw_drnav_addonly;\nextern bool hnsw_drnav_payg_random;\nextern int\thnsw_drnav_payg_decay;\nextern bool drnav_in_vacuum;\n"
    "void\t\tDrnavNote(Relation index, BlockNumber blkno, OffsetNumber offno);\n"
    "uint32\t\tDrnavCount(Relation index, BlockNumber blkno, OffsetNumber offno);\n"
    "void\t\tDrnavDecayNotes(int mode);\nuint32\t\tDrnavTakeNote(Relation index, BlockNumber blkno, OffsetNumber offno, int mode);\nbool\t\tDrnavNotesReady(void);\n"
    "#define DRNAV_LEDGER_FLAG 0x4C47")

# ---------------------------------------------------------------- GUCs + shared memory (hnsw.c)
sub(C, '#include "storage/lwlock.h"',
    '#include "storage/lwlock.h"\n#include "storage/ipc.h"\n#include "storage/shmem.h"\n'
    '#include "port/atomics.h"\n#include "utils/rel.h"')
sub(C, "int\t\t\thnsw_drnav_repair = 1;",
    "int\t\t\thnsw_drnav_repair = 1;\nbool\t\thnsw_drnav_notes = false;\nint\t\t\thnsw_drnav_payg = 0;\n"
    "bool\t\thnsw_drnav_addonly = false;\nbool\t\thnsw_drnav_payg_random = false;\nint\t\t\thnsw_drnav_payg_decay = 0;\nbool\t\tdrnav_in_vacuum = false;\n"
    r'''
/* drnav notes: hashed counters in shared memory (collisions only over-count) */
#define DRNAV_SLOTS (1 << 22)
static pg_atomic_uint32 *drnav_counts = NULL;
static shmem_request_hook_type drnav_prev_request = NULL;
static shmem_startup_hook_type drnav_prev_startup = NULL;

static void
DrnavShmemRequest(void)
{
	if (drnav_prev_request)
		drnav_prev_request();
	RequestAddinShmemSpace(sizeof(pg_atomic_uint32) * DRNAV_SLOTS);
}

static void
DrnavShmemStartup(void)
{
	bool		found;

	if (drnav_prev_startup)
		drnav_prev_startup();
	LWLockAcquire(AddinShmemInitLock, LW_EXCLUSIVE);
	drnav_counts = ShmemInitStruct("drnav notes", sizeof(pg_atomic_uint32) * DRNAV_SLOTS, &found);
	if (!found)
		for (int i = 0; i < DRNAV_SLOTS; i++)
			pg_atomic_init_u32(&drnav_counts[i], 0);
	LWLockRelease(AddinShmemInitLock);
}

static inline uint32
DrnavSlot(Relation index, BlockNumber blkno, OffsetNumber offno)
{
	uint64		k = ((uint64) blkno << 16) | offno;

	k ^= (uint64) RelationGetRelid(index) << 40;
	k ^= k >> 33;
	k *= UINT64CONST(0xff51afd7ed558ccd);
	k ^= k >> 33;
	k *= UINT64CONST(0xc4ceb9fe1a85ec53);
	k ^= k >> 33;
	return (uint32) (k & (DRNAV_SLOTS - 1));
}

bool
DrnavNotesReady(void)
{
	return drnav_counts != NULL;
}

void
DrnavNote(Relation index, BlockNumber blkno, OffsetNumber offno)
{
	if (drnav_counts != NULL && hnsw_drnav_notes && !drnav_in_vacuum)
		pg_atomic_fetch_add_u32(&drnav_counts[DrnavSlot(index, blkno, offno)], 1);
}

uint32
DrnavCount(Relation index, BlockNumber blkno, OffsetNumber offno)
{
	if (drnav_counts == NULL)
		return 0;
	return pg_atomic_read_u32(&drnav_counts[DrnavSlot(index, blkno, offno)]);
}

/* read one element's notes and clear (mode 0), halve (1) or keep (2) them */
uint32
DrnavTakeNote(Relation index, BlockNumber blkno, OffsetNumber offno, int mode)
{
	pg_atomic_uint32 *c;
	uint32		v;

	if (drnav_counts == NULL)
		return 0;
	c = &drnav_counts[DrnavSlot(index, blkno, offno)];
	if (mode == 2)
		return pg_atomic_read_u32(c);
	v = pg_atomic_exchange_u32(c, 0);
	if (mode == 1 && v > 1)
		pg_atomic_fetch_add_u32(c, v / 2);
	return v;
}

/* 0 = clear, 1 = halve (all indexes: not used by VACUUM) */
void
DrnavDecayNotes(int mode)
{
	if (drnav_counts == NULL)
		return;
	for (int i = 0; i < DRNAV_SLOTS; i++)
	{
		uint32		v = pg_atomic_read_u32(&drnav_counts[i]);

		if (v != 0)
			pg_atomic_write_u32(&drnav_counts[i], mode == 1 ? v / 2 : 0);
	}
}
''')
sub(C, """	if (!process_shared_preload_libraries_in_progress)
		HnswInitLockTranche();
""", """	if (!process_shared_preload_libraries_in_progress)
		HnswInitLockTranche();
	else
	{
		drnav_prev_request = shmem_request_hook;
		shmem_request_hook = DrnavShmemRequest;
		drnav_prev_startup = shmem_startup_hook;
		shmem_startup_hook = DrnavShmemStartup;
	}
""")
sub(C, '\tDefineCustomEnumVariable("hnsw.iterative_scan"',
    '\tDefineCustomBoolVariable("hnsw.drnav_notes", "Searches and inserts count the layer 0 elements they expand '
    '(needs shared_preload_libraries = vector)",\n'
    '\t\t\t\t\t\t\t NULL, &hnsw_drnav_notes, false, PGC_USERSET, 0, NULL, NULL, NULL);\n'
    '\tDefineCustomIntVariable("hnsw.drnav_payg", "Pay-as-you-go VACUUM: repair the most-noted damaged/ledger '
    'elements, this percent of the newly damaged count; cut the rest (0 = off)",\n'
    '\t\t\t\t\t\t\tNULL, &hnsw_drnav_payg, 0, 0, 1000, PGC_USERSET, 0, NULL, NULL, NULL);\n'
    '\tDefineCustomBoolVariable("hnsw.drnav_addonly", "VACUUM repair keeps surviving links and fills free slots",\n'
    '\t\t\t\t\t\t\t NULL, &hnsw_drnav_addonly, false, PGC_USERSET, 0, NULL, NULL, NULL);\n'
    '\tDefineCustomBoolVariable("hnsw.drnav_payg_random", "Pay-as-you-go picks damaged/ledger elements in '
    'random order instead of by notes (matched-budget control)",\n'
    '\t\t\t\t\t\t\t NULL, &hnsw_drnav_payg_random, false, PGC_USERSET, 0, NULL, NULL, NULL);\n'
    '\tDefineCustomIntVariable("hnsw.drnav_payg_decay", "After a pay-as-you-go VACUUM: 0 = clear notes, '
    '1 = halve, 2 = keep",\n'
    '\t\t\t\t\t\t\tNULL, &hnsw_drnav_payg_decay, 0, 0, 2, PGC_USERSET, 0, NULL, NULL, NULL);\n'
    '\tDefineCustomEnumVariable("hnsw.iterative_scan"')

# ---------------------------------------------------------------- notes in the search loop
sub(U, """		else
			HnswLoadUnvisitedFromDisk(cElement, unvisited, &unvisitedLength, v, index, m, lm, lc);
""", """		else
		{
			HnswLoadUnvisitedFromDisk(cElement, unvisited, &unvisitedLength, v, index, m, lm, lc);
			if (lc == 0 && hnsw_drnav_notes)
				DrnavNote(index, cElement->blkno, cElement->offno);
		}
""")

# ---------------------------------------------------------------- add-only merge in RepairGraphElement
sub(V, """	/* Overwrite tuple */
	if (!PageIndexTupleOverwrite(""", """	if (hnsw_drnav_addonly)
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
	if (!PageIndexTupleOverwrite(""")

# ---------------------------------------------------------------- pay-as-you-go pass
payg = r'''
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
 */'''
sub(V, "\n/*\n * Repair graph for all elements\n */", payg)
sub(V, """	/* Repair entry point first */
	RepairGraphEntryPoint(vacuumstate);
""", """	/* Repair entry point first */
	drnav_in_vacuum = true;
	RepairGraphEntryPoint(vacuumstate);

	if (hnsw_drnav_payg > 0)
	{
		DrnavPaygRepairGraph(vacuumstate);
		drnav_in_vacuum = false;
		return;
	}
""")
sub(V, 'HnswBench("RepairGraph", RepairGraph(&vacuumstate));',
    'HnswBench("RepairGraph", RepairGraph(&vacuumstate));\n\tdrnav_in_vacuum = false;')
print("payg patched")
