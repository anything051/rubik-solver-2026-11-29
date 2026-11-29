// Rubik's Cube solver: Kociemba two-phase search over cubie coordinates.
// Reads /input/iNNN/cube.txt, writes /output/iNNN/solution.txt (half-turn metric).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// cubie model: 8 corners (URF UFL ULB UBR DFR DLF DBL DRB),
//              12 edges (UR UF UL UB DR DF DL DB FR FL BL BR)
// a face turn maps each slot to the slot it takes its piece from (to -> from).
// ---------------------------------------------------------------------------
const CP: number[][] = [
  [3,0,1,2,4,5,6,7], // U
  [4,1,2,0,7,5,6,3], // R
  [1,5,2,3,0,4,6,7], // F
  [0,1,2,3,5,6,7,4], // D
  [0,2,6,3,4,1,5,7], // L
  [0,1,3,7,4,5,2,6], // B
];
const CO: number[][] = [
  [0,0,0,0,0,0,0,0],
  [2,0,0,1,1,0,0,2],
  [1,2,0,0,2,1,0,0],
  [0,0,0,0,0,0,0,0],
  [0,1,2,0,0,2,1,0],
  [0,0,1,2,0,0,2,1],
];
const EP: number[][] = [
  [3,0,1,2,4,5,6,7,8,9,10,11],
  [8,1,2,3,11,5,6,7,4,9,10,0],
  [0,9,2,3,4,8,6,7,1,5,10,11],
  [0,1,2,3,5,6,7,4,8,9,10,11],
  [0,1,10,3,4,5,9,7,8,2,6,11],
  [0,1,2,11,4,5,6,10,8,9,3,7],
];
const EO: number[][] = [
  [0,0,0,0,0,0,0,0,0,0,0,0],
  [0,0,0,0,0,0,0,0,0,0,0,0],
  [0,1,0,0,0,1,0,0,1,1,0,0],
  [0,0,0,0,0,0,0,0,0,0,0,0],
  [0,0,0,0,0,0,0,0,0,0,0,0],
  [0,0,0,1,0,0,0,1,0,0,1,1],
];

class State {
  cp: Uint8Array; co: Uint8Array; ep: Uint8Array; eo: Uint8Array;
  constructor(cp?: Uint8Array, co?: Uint8Array, ep?: Uint8Array, eo?: Uint8Array) {
    this.cp = cp ?? Uint8Array.from([0,1,2,3,4,5,6,7]);
    this.co = co ?? new Uint8Array(8);
    this.ep = ep ?? Uint8Array.from([0,1,2,3,4,5,6,7,8,9,10,11]);
    this.eo = eo ?? new Uint8Array(12);
  }
}

const N_MOVES = 18;
const P2_MOVES = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
// every face turn in cubie form: moves[f*3 + (p-1)] = that face turned p quarter turns
const MOVES: State[] = (() => {
  const out: State[] = [];
  for (let f = 0; f < 6; f++) {
    let cur = new State(Uint8Array.from(CP[f]), Uint8Array.from(CO[f]), Uint8Array.from(EP[f]), Uint8Array.from(EO[f]));
    for (let p = 1; p <= 3; p++) {
      if (p > 1) cur = mul(cur, new State(Uint8Array.from(CP[f]), Uint8Array.from(CO[f]), Uint8Array.from(EP[f]), Uint8Array.from(EO[f])));
      out.push(cur);
    }
  }
  return out;
})();

function mul(a: State, b: State): State {
  const cp = new Uint8Array(8), co = new Uint8Array(8), ep = new Uint8Array(12), eo = new Uint8Array(12);
  for (let to = 0; to < 8; to++) { const from = b.cp[to]; cp[to] = a.cp[from]; co[to] = (a.co[from] + b.co[to]) % 3; }
  for (let to = 0; to < 12; to++) { const from = b.ep[to]; ep[to] = a.ep[from]; eo[to] = (a.eo[from] + b.eo[to]) % 2; }
  return new State(cp, co, ep, eo);
}

function apply(s: State, m: number, into: State): State {
  const mv = MOVES[m];
  for (let to = 0; to < 8; to++) { const from = mv.cp[to]; into.cp[to] = s.cp[from]; into.co[to] = (s.co[from] + mv.co[to]) % 3; }
  for (let to = 0; to < 12; to++) { const from = mv.ep[to]; into.ep[to] = s.ep[from]; into.eo[to] = (s.eo[from] + mv.eo[to]) % 2; }
  return into;
}

// ---------------------------------------------------------------------------
// coordinates
// ---------------------------------------------------------------------------
const TW_N = 2187, FL_N = 2048, SL_N = 495, CP_N = 40320, EP_N = 40320, SP_N = 24;

function twistOf(co: Uint8Array): number {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
}
function twistTo(t: number, co: Uint8Array): void {
  let sum = 0;
  for (let i = 0; i < 7; i++) { const v = t % 3; co[i] = v; sum += v; t = (t - v) / 3; }
  co[7] = (3 - (sum % 3)) % 3;
}
function flipOf(eo: Uint8Array): number {
  let f = 0;
  for (let i = 10; i >= 0; i--) f = f * 2 + eo[i];
  return f;
}
function flipTo(f: number, eo: Uint8Array): void {
  let sum = 0;
  for (let i = 0; i < 11; i++) { const v = f & 1; eo[i] = v; sum += v; f >>= 1; }
  eo[11] = sum & 1;
}

// slice coordinate: which positions hold one of the four middle-layer edges (FR FL BL BR)
const SLICE_MASK = new Uint16Array(SL_N);
const MASK_SLICE = new Int16Array(4096).fill(-1);
(() => {
  let n = 0;
  for (let mask = 0; mask < 4096; mask++) {
    if (popcount(mask) === 4) { MASK_SLICE[mask] = n; SLICE_MASK[n] = mask; n++; }
  }
})();
function popcount(x: number): number { let c = 0; while (x) { x &= x - 1; c++; } return c; }

function sliceOf(ep: Uint8Array): number {
  let mask = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) mask |= 1 << i;
  return MASK_SLICE[mask];
}

// permutation rank (Lehmer) over n items
function permRank(p: Uint8Array, n: number, fact: Int32Array): number {
  let r = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    r += c * fact[n - 1 - i];
  }
  return r;
}
function permUnrank(r: number, n: number, fact: Int32Array, out: Uint8Array): void {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = fact[n - 1 - i];
    const idx = Math.floor(r / f);
    r -= idx * f;
    out[i] = avail[idx];
    avail.splice(idx, 1);
  }
}
const FACT = (() => { const f = new Int32Array(13); f[0] = 1; for (let i = 1; i < 13; i++) f[i] = f[i - 1] * i; return f; })();

function cpOf(s: State): number { return permRank(s.cp, 8, FACT); }
function epOf(s: State): number {
  const p = new Uint8Array(8);
  for (let i = 0; i < 8; i++) p[i] = s.ep[i];
  return permRank(p, 8, FACT);
}
function spOf(s: State): number {
  const p = new Uint8Array(4);
  for (let i = 0; i < 4; i++) p[i] = s.ep[8 + i] - 8;
  return permRank(p, 4, FACT);
}

// ---------------------------------------------------------------------------
// move tables + pruning tables
// ---------------------------------------------------------------------------
const twMove = new Uint16Array(TW_N * N_MOVES);
const flMove = new Uint16Array(FL_N * N_MOVES);
const slMove = new Uint16Array(SL_N * N_MOVES);
const cpMove = new Uint16Array(CP_N * N_MOVES);
const epMove = new Uint16Array(EP_N * N_MOVES);
const spMove = new Uint8Array(SP_N * N_MOVES);

function buildMoveTables(): void {
  const co = new Uint8Array(8), eo = new Uint8Array(12);
  const s = new State(), t = new State();
  // twist
  for (let i = 0; i < TW_N; i++) {
    twistTo(i, co); s.co.set(co);
    for (let m = 0; m < N_MOVES; m++) { apply(s, m, t); twMove[i * N_MOVES + m] = twistOf(t.co); }
  }
  // flip
  for (let i = 0; i < FL_N; i++) {
    flipTo(i, eo); s.eo.set(eo);
    for (let m = 0; m < N_MOVES; m++) { apply(s, m, t); flMove[i * N_MOVES + m] = flipOf(t.eo); }
  }
  // slice (by mask)
  const mask = new Uint16Array(12);
  for (let i = 0; i < SL_N; i++) {
    const mk = SLICE_MASK[i];
    for (let m = 0; m < N_MOVES; m++) {
      const mv = MOVES[m];
      let out = 0;
      for (let to = 0; to < 12; to++) if (mk & (1 << mv.ep[to])) out |= 1 << to;
      slMove[i * N_MOVES + m] = MASK_SLICE[out];
    }
  }
  // corner permutation
  const pc = new Uint8Array(8), pe = new Uint8Array(8), ps = new Uint8Array(4);
  for (let i = 0; i < CP_N; i++) {
    permUnrank(i, 8, FACT, pc); s.cp.set(pc);
    for (let m = 0; m < N_MOVES; m++) { apply(s, m, t); cpMove[i * N_MOVES + m] = cpOf(t); }
  }
  for (let i = 0; i < EP_N; i++) {
    permUnrank(i, 8, FACT, pe);
    s.ep.set(pe); for (let j = 0; j < 4; j++) s.ep[8 + j] = 8 + j;
    for (const m of P2_MOVES) { apply(s, m, t); epMove[i * N_MOVES + m] = epOf(t); }
  }
  for (let i = 0; i < SP_N; i++) {
    permUnrank(i, 4, FACT, ps);
    for (let j = 0; j < 4; j++) s.ep[8 + j] = 8 + ps[j];
    for (const m of P2_MOVES) { apply(s, m, t); spMove[i * N_MOVES + m] = spOf(t); }
  }
}

const sTwSl = new Uint8Array(TW_N * SL_N).fill(255);
const sTwFl = new Uint8Array(TW_N * FL_N).fill(255);
const sFlSl = new Uint8Array(FL_N * SL_N).fill(255);
const sCpSp = new Uint8Array(CP_N * SP_N).fill(255);
const sCpOnly = new Uint8Array(CP_N);

function buildCornerOnly(): void {
  for (let cp = 0; cp < CP_N; cp++) {
    let distance = 255;
    for (let sp = 0; sp < SP_N; sp++) distance = Math.min(distance, sCpSp[cp * SP_N + sp]);
    sCpOnly[cp] = distance;
  }
}
const sEpSp = new Uint8Array(EP_N * SP_N).fill(255);


function buildPruning(): void {
  // twist x slice: goal (twist 0, slice of solved = all slice edges in place)
  {
    // find the rank of mask bits 8..11
    const solvedMask = 0b111100000000 >>> 0;
    const gs = MASK_SLICE[solvedMask];
    const t = sTwSl; t.fill(255);
    const q = new Int32Array(TW_N * SL_N); let h = 0, tl = 0;
    const start = 0 * SL_N + gs; t[start] = 0; q[tl++] = start;
    while (h < tl) {
      const cur = q[h++]; const d = t[cur];
      const tw = (cur / SL_N) | 0, sl = cur - tw * SL_N;
      for (let m = 0; m < N_MOVES; m++) {
        const ntw = twMove[tw * N_MOVES + m], nsl = slMove[sl * N_MOVES + m];
        const nxt = ntw * SL_N + nsl;
        if (t[nxt] === 255) { t[nxt] = d + 1; q[tl++] = nxt; }
      }
    }
  }
  {
    // twist x flip: the strongest bound on the first phase
    const t = sTwFl; t.fill(255);
    const q = new Int32Array(TW_N * FL_N); let h = 0, tl = 0;
    t[0] = 0; q[tl++] = 0;
    while (h < tl) {
      const cur = q[h++]; const d = t[cur];
      const tw = (cur / FL_N) | 0, fl = cur - tw * FL_N;
      for (let m = 0; m < N_MOVES; m++) {
        const nxt = twMove[tw * N_MOVES + m] * FL_N + flMove[fl * N_MOVES + m];
        if (t[nxt] === 255) { t[nxt] = d + 1; q[tl++] = nxt; }
      }
    }
  }
  {
    const solvedMask = 0b111100000000 >>> 0;
    const gs = MASK_SLICE[solvedMask];
    const t = sFlSl; t.fill(255);
    const q = new Int32Array(FL_N * SL_N); let h = 0, tl = 0;
    const start = 0 * SL_N + gs; t[start] = 0; q[tl++] = start;
    while (h < tl) {
      const cur = q[h++]; const d = t[cur];
      const fl = (cur / SL_N) | 0, sl = cur - fl * SL_N;
      for (let m = 0; m < N_MOVES; m++) {
        const nfl = flMove[fl * N_MOVES + m], nsl = slMove[sl * N_MOVES + m];
        const nxt = nfl * SL_N + nsl;
        if (t[nxt] === 255) { t[nxt] = d + 1; q[tl++] = nxt; }
      }
    }
  }
  // phase 2 tables over the 10 moves that keep G1
  {
    const t = sCpSp; t.fill(255);
    const q = new Int32Array(CP_N * SP_N); let h = 0, tl = 0;
    t[0] = 0; q[tl++] = 0;
    while (h < tl) {
      const cur = q[h++]; const d = t[cur];
      const cp = (cur / SP_N) | 0, sp = cur - cp * SP_N;
      for (const m of P2_MOVES) {
        const nxt = cpMove[cp * N_MOVES + m] * SP_N + spMove[sp * N_MOVES + m];
        if (t[nxt] === 255) { t[nxt] = d + 1; q[tl++] = nxt; }
      }
    }
  }
  {
    const t = sEpSp; t.fill(255);
    const q = new Int32Array(EP_N * SP_N); let h = 0, tl = 0;
    t[0] = 0; q[tl++] = 0;
    while (h < tl) {
      const cur = q[h++]; const d = t[cur];
      const ep = (cur / SP_N) | 0, sp = cur - ep * SP_N;
      for (const m of P2_MOVES) {
        const nxt = epMove[ep * N_MOVES + m] * SP_N + spMove[sp * N_MOVES + m];
        if (t[nxt] === 255) { t[nxt] = d + 1; q[tl++] = nxt; }
      }
    }
  }
}


// Keep the placements of UR/UF/UL/UB along with all eight corners. This
// complements the bounds that pair either full permutation with the slice.
const EC_N = 70;
const edgeComb = new Uint8Array(EP_N);
const sCpEc = new Uint8Array(CP_N * EC_N).fill(255);

function buildCornerEdgePruning(): void {
  const ecMove = new Uint8Array(EC_N * N_MOVES);
  const maskToComb = new Uint8Array(256);
  let combCount = 0;
  for (let mask = 0; mask < 256; mask++) {
    if (popcount(mask) === 4) maskToComb[mask] = combCount++;
  }

  const edges = new Uint8Array(8);
  for (let rank = 0; rank < EP_N; rank++) {
    permUnrank(rank, 8, FACT, edges);
    let mask = 0;
    for (let i = 0; i < 8; i++) if (edges[i] < 4) mask |= 1 << i;
    edgeComb[rank] = maskToComb[mask];
  }
  for (let mask = 0; mask < 256; mask++) {
    if (popcount(mask) !== 4) continue;
    for (const m of P2_MOVES) {
      let nextMask = 0;
      for (let i = 0; i < 8; i++) {
        if (mask & (1 << MOVES[m].ep[i])) nextMask |= 1 << i;
      }
      ecMove[maskToComb[mask] * N_MOVES + m] = maskToComb[nextMask];
    }
  }

  const queue = new Int32Array(sCpEc.length);
  let head = 0, tail = 1;
  sCpEc[0] = 0;
  while (head < tail) {
    const cur = queue[head++];
    const cp = (cur / EC_N) | 0;
    const ec = cur - cp * EC_N;
    const distance = sCpEc[cur] + 1;
    for (const m of P2_MOVES) {
      const next = cpMove[cp * N_MOVES + m] * EC_N + ecMove[ec * N_MOVES + m];
      if (sCpEc[next] !== 255) continue;
      sCpEc[next] = distance;
      queue[tail++] = next;
    }
  }
}

// ---------------------------------------------------------------------------
// search
// Each pair of opposite faces commutes. Keep its ascending order at each
// search phase and exclude consecutive turns of the same face.
const SL_SOLVED = MASK_SLICE[0xF00];

// Distances to G1 in (twist, flip, slice), truncated at EXACT_PHASE_ONE_DEPTH.
// The eight sign flips of the axes preserve G1. Each orbit representative
// uses two bits: 0 unknown, 1 at distance 0..7, 2 at distance 8, 3 at 9.
// For the sparse 0..7 region, store the exact depth with its descent mask.
const EXACT_PHASE_ONE_DEPTH = 9;
const MASK_MOVES = (1 << N_MOVES) - 1;
const SIGN_SYMMETRIES = 8;
const TWIST_FIRST = new Uint8Array(TW_N);
const TWIST_MATCH = new Uint8Array(TW_N);
const TWIST_ROW = new Uint32Array(TW_N);
const FLIP_SIGN = new Uint32Array(FL_N * SIGN_SYMMETRIES);
const SLICE_SIGN = new Uint16Array(SL_N * SIGN_SYMMETRIES);
let exactPhaseOne: Uint8Array;

function signedFace(face: number, symmetry: number): number {
  return (symmetry & (1 << (face % 3))) ? (face + 3) % 6 : face;
}

function signedSlots(stickers: number[][], symmetry: number): number[] {
  const masks = stickers.map(slot => slot.reduce((mask, i) => mask | (1 << ((i / 9) | 0)), 0));
  return stickers.map(slot => {
    const mask = slot.reduce((bits, i) => bits | (1 << signedFace((i / 9) | 0, symmetry)), 0);
    return masks.indexOf(mask);
  });
}

function phaseOneOrbit(tw: number, fl: number, sl: number): number {
  let bestSym = TWIST_FIRST[tw];
  const flipRow = fl * SIGN_SYMMETRIES, sliceRow = sl * SIGN_SYMMETRIES;
  let orbit = FLIP_SIGN[flipRow + bestSym] + SLICE_SIGN[sliceRow + bestSym];
  let matching = TWIST_MATCH[tw];
  while (matching !== 0) {
    const sym = 31 - Math.clz32(matching & -matching);
    const candidate = FLIP_SIGN[flipRow + sym] + SLICE_SIGN[sliceRow + sym];
    if (candidate < orbit) {
      orbit = candidate;
      bestSym = sym;
    }
    matching &= matching - 1;
  }
  return ((TWIST_ROW[tw] + orbit) << 3) | bestSym;
}

const DESCENT_BITS = 22;
const DESCENT_SIZE = 1 << DESCENT_BITS;
const descentKeys = new Uint32Array(DESCENT_SIZE);
const descentMoves = new Uint32Array(DESCENT_SIZE);

function descentSlot(key: number): number {
  let i = Math.imul(key ^ (key >>> 16), 0x9e3779b1) >>> (32 - DESCENT_BITS);
  while (descentKeys[i] !== 0 && descentKeys[i] !== key + 1) {
    i = (i + 1) & (DESCENT_SIZE - 1);
  }
  return i;
}

function exactDistance(key: number): number {
  const band = (exactPhaseOne[key >>> 2] >>> ((key & 3) << 1)) & 3;
  if (band === 0) return 15;
  if (band === 1) return descentMoves[descentSlot(key)] >>> N_MOVES;
  return band + 6;
}

function buildExactPhaseOne(): void {
  const cornerMap = Array.from({ length: SIGN_SYMMETRIES }, (_, sym) => signedSlots(CORNER_FACELET, sym));
  const edgeMap = Array.from({ length: SIGN_SYMMETRIES }, (_, sym) => signedSlots(EDGE_FACELET, sym));
  const flipsSign = cornerMap.map((_, sym) => popcount(sym) & 1);
  const twistReps: number[] = [];
  const rawRow = new Uint32Array(TW_N);
  const co = new Uint8Array(8), next = new Uint8Array(8);
  for (let tw = 0; tw < TW_N; tw++) {
    twistTo(tw, co);
    let min = TW_N, matching = 0;
    for (let sym = 0; sym < SIGN_SYMMETRIES; sym++) {
      for (let i = 0; i < 8; i++) {
        next[cornerMap[sym][i]] = flipsSign[sym] ? (3 - co[i]) % 3 : co[i];
      }
      const ntw = twistOf(next);
      if (ntw < min) {
        min = ntw;
        matching = 0;
      }
      if (ntw === min) matching |= 1 << sym;
    }
    if (tw === min) {
      rawRow[min] = twistReps.length * FL_N * SL_N;
      twistReps.push(min);
    }
    TWIST_ROW[tw] = rawRow[min];
    TWIST_FIRST[tw] = 31 - Math.clz32(matching & -matching);
    TWIST_MATCH[tw] = matching & (matching - 1);
  }

  for (let sym = 0; sym < SIGN_SYMMETRIES; sym++) {
    const positions = edgeMap[sym];
    const remap = new Uint16Array(1 << 12);
    for (let mask = 1; mask < remap.length; mask++) {
      const rest = mask & (mask - 1);
      remap[mask] = remap[rest] | (1 << positions[31 - Math.clz32(mask ^ rest)]);
    }
    for (let fl = 0; fl < FL_N; fl++) {
      const bits = fl | ((popcount(fl) & 1) << 11);
      FLIP_SIGN[fl * SIGN_SYMMETRIES + sym] = (remap[bits] & (FL_N - 1)) * SL_N;
    }
    for (let sl = 0; sl < SL_N; sl++) {
      SLICE_SIGN[sl * SIGN_SYMMETRIES + sym] = MASK_SLICE[remap[SLICE_MASK[sl]]];
    }
  }

  const packed = exactPhaseOne = new Uint8Array(Math.ceil(twistReps.length * FL_N * SL_N / 4));
  const chunkBits = 18, chunkSize = 1 << chunkBits, chunkMask = chunkSize - 1;
  const queue: (Uint32Array | null)[] = [new Uint32Array(chunkSize)];
  let head = 0, tail = 1;
  const goal = phaseOneOrbit(0, 0, SL_SOLVED) >>> 3;
  queue[0]![0] = goal;
  packed[goal >>> 2] |= 1 << ((goal & 3) << 1);
  descentKeys[descentSlot(goal)] = goal + 1;

  const reps = Uint16Array.from(twistReps);
  for (let depth = 1; depth <= 8; depth++) {
    const end = tail;
    const newBand = depth === 8 ? 2 : 1;
    for (; head < end; head++) {
      const chunk = head >>> chunkBits, offset = head & chunkMask;
      const key = queue[chunk]![offset];
      if (offset === chunkMask) queue[chunk] = null;
      const tf = (key / SL_N) | 0;
      const tw = reps[tf >>> 11] * N_MOVES;
      const fl = (tf & (FL_N - 1)) * N_MOVES;
      const sl = (key - tf * SL_N) * N_MOVES;
      let descending = 0;
      for (let m = 0; m < N_MOVES; m++) {
        const k = phaseOneOrbit(twMove[tw + m], flMove[fl + m], slMove[sl + m]) >>> 3;
        const byte = k >>> 2, shift = (k & 3) << 1;
        const old = packed[byte];
        const band = (old >>> shift) & 3;
        if (band !== 0) {
          if (depth >= 3 && band === 1 && (descentMoves[descentSlot(k)] >>> N_MOVES) === depth - 2) {
            descending |= 1 << m;
          }
          continue;
        }
        packed[byte] = old | (newBand << shift);
        if (depth < 8) {
          const slot = descentSlot(k);
          descentKeys[slot] = k + 1;
          descentMoves[slot] = depth << N_MOVES;
          if ((tail & chunkMask) === 0) queue.push(new Uint32Array(chunkSize));
          queue[tail >>> chunkBits]![tail & chunkMask] = k;
          tail++;
        }
      }
      if (depth >= 3) descentMoves[descentSlot(key)] |= descending;
    }
  }
  queue.length = 0;

  // Expand distance-eight entries by scanning their two-bit tags. Marking
  // a new distance-nine entry cannot create a new distance-eight tag.
  for (let byte = 0; byte < packed.length; byte++) {
    const tags = packed[byte];
    let frontier = ((tags >>> 1) & ~tags) & 0x55;
    while (frontier !== 0) {
      const bit = 31 - Math.clz32(frontier & -frontier);
      frontier &= frontier - 1;
      const key = (byte << 2) + (bit >>> 1);
      const tf = (key / SL_N) | 0;
      const tw = reps[tf >>> 11] * N_MOVES;
      const fl = (tf & (FL_N - 1)) * N_MOVES;
      const sl = (key - tf * SL_N) * N_MOVES;
      for (let m = 0; m < N_MOVES; m++) {
        const k = phaseOneOrbit(twMove[tw + m], flMove[fl + m], slMove[sl + m]) >>> 3;
        const target = k >>> 2, shift = (k & 3) << 1;
        const old = packed[target];
        if (((old >>> shift) & 3) === 0) packed[target] = old | (3 << shift);
      }
    }
  }
}

function shortPhaseOneBound(tw: number, fl: number, sl: number): number {
  return exactDistance(phaseOneOrbit(tw, fl, sl) >>> 3);
}

const NO_FACE = 6;
const faceOf = (m: number): number => (m / 3) | 0;
const ALL_MOVES = Array.from({ length: N_MOVES }, (_, m) => m);
const P1_NEXT = legalMoves(ALL_MOVES);
const P2_NEXT = legalMoves(P2_MOVES);
const P1_MASK = Uint32Array.from(P1_NEXT, moves => moves.reduce((mask, m) => mask | (1 << m), 0));
const MOVE_SIGN = Array.from({ length: SIGN_SYMMETRIES }, (_, sym) => Uint8Array.from(ALL_MOVES, m => {
  const power = (popcount(sym) & 1) ? 2 - m % 3 : m % 3;
  return signedFace(faceOf(m), sym) * 3 + power;
}));
const TW_HIT = new Uint32Array(TW_N);
const FL_HIT = new Uint32Array(FL_N);
const SL_HIT = new Uint32Array(SL_N);
let NON_PHASE_TWO_MASK = 0;

function buildGoalMasks(): void {
  for (const m of PREMOVES) NON_PHASE_TWO_MASK |= 1 << m;
  for (let m = 0; m < N_MOVES; m++) {
    const bit = 1 << m;
    for (let i = 0; i < TW_N; i++) if (twMove[i * N_MOVES + m] === 0) TW_HIT[i] |= bit;
    for (let i = 0; i < FL_N; i++) if (flMove[i * N_MOVES + m] === 0) FL_HIT[i] |= bit;
    for (let i = 0; i < SL_N; i++) if (slMove[i * N_MOVES + m] === SL_SOLVED) SL_HIT[i] |= bit;
  }
}
const IN_PHASE_TWO = ALL_MOVES.map(m => P2_MOVES.includes(m));

function legalMoves(moves: number[]): number[][] {
  return Array.from({ length: 7 }, (_, last) => moves.filter(m => {
    const face = faceOf(m);
    return last === NO_FACE || (face !== last && face + 3 !== last);
  }));
}

function p1h(tw: number, fl: number, sl: number): number {
  return Math.min(EXACT_PHASE_ONE_DEPTH + 1, shortPhaseOneBound(tw, fl, sl));
}

function p2h(cp: number, ep: number, sp: number): number {
  return Math.max(sCpSp[cp * SP_N + sp], sEpSp[ep * SP_N + sp], sCpEc[cp * EC_N + edgeComb[ep]]);
}

function inverse(cube: State): State {
  const inv = new State();
  for (let i = 0; i < 8; i++) {
    inv.cp[cube.cp[i]] = i;
    inv.co[cube.cp[i]] = (3 - cube.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    inv.ep[cube.ep[i]] = i;
    inv.eo[cube.ep[i]] = cube.eo[i];
  }
  return inv;
}

interface View {
  cube: State;
  cp: number;
  lazy: boolean;
  axis: number;
  inverted: boolean;
  suffix: number[];
  tw: number;
  fl: number;
  sl: number;
  minDepth: number;
  nodes: number;
}

function makeView(cube: State, axis: number, inverted: boolean, suffix: number[] = []): View {
  const tw = twistOf(cube.co), fl = flipOf(cube.eo), sl = sliceOf(cube.ep);
  return { cube, cp: cpOf(cube), lazy: false, axis, inverted, suffix, tw, fl, sl, minDepth: p1h(tw, fl, sl), nodes: 0 };
}

// Cycle U/R/F and D/L/B together. Rotating both sticker positions and
// colors keeps the solved state fixed and preserves turn direction.
function rotateFace(face: number, axis: number): number {
  return face - face % 3 + ((face % 3 + axis) % 3);
}

function rotationMap(axis: number): number[] {
  const map = Array.from({ length: 54 }, (_, i) => i);
  for (const positions of [CORNER_FACELET, EDGE_FACELET]) {
    for (const slot of positions) {
      const faces = slot.map(i => rotateFace((i / 9) | 0, axis));
      const dest = positions.find(other => other.every(i => faces.includes((i / 9) | 0)))!;
      for (let i = 0; i < slot.length; i++) {
        map[slot[i]] = dest.find(j => ((j / 9) | 0) === faces[i])!;
      }
    }
  }
  for (let f = 0; f < 6; f++) map[f * 9 + 4] = rotateFace(f, axis) * 9 + 4;
  return map;
}

function makeViews(facelets: string): View[] {
  const views: View[] = [];
  for (let axis = 0; axis < 3; axis++) {
    let cubeText = facelets;
    if (axis > 0) {
      const rotated = new Array<string>(54);
      const map = ROTATIONS[axis - 1];
      for (let i = 0; i < 54; i++) rotated[map[i]] = FACE[rotateFace(FACE.indexOf(facelets[i]), axis)];
      cubeText = rotated.join('');
    }
    const cube = fromFacelets(cubeText);
    views.push(makeView(cube, axis, false), makeView(inverse(cube), axis, true));
  }
  return views;
}

const P1_PATH = new Uint8Array(16);
const P2_PATH = new Uint8Array(19);
const REPLAY = Array.from({ length: P1_PATH.length }, () => new State());
let work = 0;
let workLimit = 0;
let best: number[] | null = null;
let view: View;
let requireShorter = false;
let phaseOneLength = 0;

function oppositeFaces(a: number, b: number): boolean {
  return a + 3 === b || b + 3 === a;
}

function inverseMove(m: number): number {
  return m + 2 - 2 * (m % 3);
}

// Canonicalize each block of consecutive moves on one axis. Opposite
// turns commute, so turns of either face can be combined independently.
function appendMoves(d1: number, d2: number): number[] {
  const moves = [...P1_PATH.subarray(0, d1), ...P2_PATH.subarray(0, d2)];
  for (const m of view.suffix) {
    const face = faceOf(m);
    let at = moves.length - 1;
    if (at >= 0 && oppositeFaces(face, faceOf(moves[at]))) at--;
    if (at >= 0 && faceOf(moves[at]) === face) {
      const power = (moves[at] % 3 + m % 3 + 2) % 4;
      if (power === 0) moves.splice(at, 1);
      else moves[at] = face * 3 + power - 1;
    } else {
      moves.push(m);
    }
  }
  return moves;
}

function saveSolution(d1: number, d2: number): void {
  // For P * cube * moves = identity, cube * moves * P is also solved.
  const moves = appendMoves(d1, d2);
  if (view.inverted) moves.reverse();
  for (let i = 0; i < moves.length; i++) {
    const m = view.inverted ? inverseMove(moves[i]) : moves[i];
    moves[i] = rotateFace(faceOf(m), 3 - view.axis) * 3 + m % 3;
  }
  best = moves;
}

function phaseTwo(cp: number, ep: number, sp: number, left: number, last: number, at: number): boolean {
  if (work >= workLimit) return false;
  work++;
  if (left === 0) {
    return cp === 0 && ep === 0 && sp === 0 &&
      (!requireShorter || appendMoves(phaseOneLength, at).length < best!.length);
  }
  if (sEpSp[ep * SP_N + sp] > left || sCpSp[cp * SP_N + sp] > left ||
      sCpEc[cp * EC_N + edgeComb[ep]] > left) return false;

  const cpRow = cp * N_MOVES, epRow = ep * N_MOVES, spRow = sp * N_MOVES;
  const next = P2_NEXT[last];
  for (let i = 0; i < next.length; i++) {
    const m = next[i];
    P2_PATH[at] = m;
    if (phaseTwo(cpMove[cpRow + m], epMove[epRow + m], spMove[spRow + m], left - 1, faceOf(m), at + 1)) {
      return true;
    }
    if (work >= workLimit) return false;
  }
  return false;
}

const LAZY_PREP = [new State(), new State()];

function probeTail(d1: number, last: number, corner = -1): void {
  const cap = Math.min(18, best ? best.length - d1 - 1 - Math.max(0, view.suffix.length - 1) : 18);
  if (cap < 0) return;
  let cp = corner;
  if (cp < 0) {
    cp = view.cp;
    for (let i = 0; i < d1; i++) cp = cpMove[cp * N_MOVES + P1_PATH[i]];
  }
  if (sCpOnly[cp] > cap) return;

  let cube = view.cube;
  if (view.lazy) {
    for (let i = view.suffix.length - 1; i >= 0; i--) {
      const next = LAZY_PREP[i & 1];
      prepend(cube, view.suffix[i], next);
      cube = next;
    }
  }
  for (let i = 0; i < d1; i++) cube = apply(cube, P1_PATH[i], REPLAY[i]);
  const sp = spOf(cube);
  if (sCpSp[cp * SP_N + sp] > cap) return;
  const ep = epOf(cube);
  phaseOneLength = d1;
  for (let d2 = p2h(cp, ep, sp); d2 <= cap && work < workLimit; d2++) {
    requireShorter = best !== null && d1 + d2 + view.suffix.length >= best.length;
    if (phaseTwo(cp, ep, sp, d2, last, 0)) {
      saveSolution(d1, d2);
      return;
    }
  }
}

function finishPhaseOne(tw: number, fl: number, sl: number, last: number, at: number): void {
  let moves = TW_HIT[tw] & FL_HIT[fl] & SL_HIT[sl] & NON_PHASE_TWO_MASK & P1_MASK[last];
  while (moves !== 0 && work < workLimit) {
    const m = 31 - Math.clz32(moves & -moves);
    moves &= moves - 1;
    work++;
    P1_PATH[at] = m;
    probeTail(at + 1, faceOf(m));
  }
}

function phaseOne(tw: number, fl: number, sl: number, left: number, last: number, at: number): void {
  if (work >= workLimit) return;
  work++;
  if (left === 1) {
    finishPhaseOne(tw, fl, sl, last, at);
    return;
  }
  if (sTwSl[tw * SL_N + sl] > left || sFlSl[fl * SL_N + sl] > left ||
      sTwFl[tw * FL_N + fl] > left) return;
  if (left === 0) {
    if (at === 0) probeTail(at, last);
    return;
  }
  if (left <= EXACT_PHASE_ONE_DEPTH) {
    const orbit = phaseOneOrbit(tw, fl, sl);
    const distance = exactDistance(orbit >>> 3);
    if (distance > left) return;
  }

  const twRow = tw * N_MOVES, flRow = fl * N_MOVES, slRow = sl * N_MOVES;
  const next = P1_NEXT[last];
  for (let i = 0; i < next.length; i++) {
    const m = next[i];
    P1_PATH[at] = m;
    phaseOne(twMove[twRow + m], flMove[flRow + m], slMove[slRow + m], left - 1, faceOf(m), at + 1);
    if (work >= workLimit) return;
  }
}

// Quotas count deterministic work. The regular portfolio has a per-cube
// cap, and the broad finishing pass shares fixed pools across the batch.
const BASE_QUOTA = 58_000_000;
let baseLeft = 0;
// In the unlikely event that the short-solution portfolio finds nothing,
// construct a solution without depending on its search budgets. Phase one
// has diameter 12, so the complete outer prefix is at most 12 minus the table radius.
function reachDomino(tw: number, fl: number, sl: number, left: number, last: number, moves: number[]): boolean {
  let distance = shortPhaseOneBound(tw, fl, sl);
  if (distance <= EXACT_PHASE_ONE_DEPTH) {
    while (distance > 0) {
      const t = tw * N_MOVES, f = fl * N_MOVES, s = sl * N_MOVES;
      for (let m = 0; m < N_MOVES; m++) {
        const nt = twMove[t + m], nf = flMove[f + m], ns = slMove[s + m];
        if (shortPhaseOneBound(nt, nf, ns) !== distance - 1) continue;
        moves.push(m);
        tw = nt; fl = nf; sl = ns;
        distance--;
        break;
      }
    }
    return true;
  }
  if (left === 0) return false;
  for (const m of P1_NEXT[last]) {
    moves.push(m);
    if (reachDomino(twMove[tw * N_MOVES + m], flMove[fl * N_MOVES + m],
      slMove[sl * N_MOVES + m], left - 1, faceOf(m), moves)) return true;
    moves.pop();
  }
  return false;
}

interface EdgeCycle {
  edges: Uint8Array;
  seq: number[];
}

function edgeCycles(): EdgeCycle[] {
  // This U permutation cycles UR, UF and UL, with all other cubies fixed.
  const first: EdgeCycle = {
    edges: Uint8Array.from([1, 2, 0, 3, 4, 5, 6, 7]),
    seq: [3, 2, 3, 0, 3, 0, 3, 2, 5, 2, 4],
  };
  const seen = new Uint8Array(EP_N);
  seen[permRank(first.edges, 8, FACT)] = 1;
  const queue = [first];
  const generators: EdgeCycle[] = [];
  for (let i = 0; i < queue.length; i++) {
    const cycle = queue[i];
    // The cycles on (UR, UF, x), in both directions, generate A8.
    if (cycle.edges[0] !== 0 && cycle.edges[1] !== 1) generators.push(cycle);
    for (const m of P2_MOVES) {
      const p = MOVES[m].ep, q = MOVES[inverseMove(m)].ep;
      const edges = new Uint8Array(8);
      for (let j = 0; j < 8; j++) edges[j] = p[cycle.edges[q[j]]];
      const id = permRank(edges, 8, FACT);
      if (seen[id]) continue;
      seen[id] = 1;
      queue.push({ edges, seq: [m, ...cycle.seq, inverseMove(m)] });
    }
  }
  return generators;
}

function restoreEdges(rank: number, solution: number[]): void {
  if (rank === 0) return;
  const cycles = edgeCycles();
  const parents = new Int32Array(EP_N).fill(-1);
  const applied = new Uint8Array(EP_N);
  const queue = new Uint16Array(EP_N);
  const edges = new Uint8Array(8), next = new Uint8Array(8);
  let head = 0, tail = 1;
  parents[0] = 0;
  while (head < tail && parents[rank] < 0) {
    const from = queue[head++];
    permUnrank(from, 8, FACT, edges);
    for (let i = 0; i < cycles.length; i++) {
      const cycle = cycles[i].edges;
      for (let j = 0; j < 8; j++) next[j] = edges[cycle[j]];
      const id = permRank(next, 8, FACT);
      if (parents[id] >= 0) continue;
      parents[id] = from;
      applied[id] = i;
      queue[tail++] = id;
    }
  }
  if (parents[rank] < 0) throw new Error('Invalid edge parity');
  while (rank !== 0) {
    const seq = cycles[applied[rank]].seq;
    for (let i = seq.length - 1; i >= 0; i--) solution.push(inverseMove(seq[i]));
    rank = parents[rank];
  }
}

function constructiveSolution(root: View): number[] {
  const moves: number[] = [];
  if (!reachDomino(root.tw, root.fl, root.sl, 12 - EXACT_PHASE_ONE_DEPTH, NO_FACE, moves)) {
    throw new Error('Invalid cube coordinates');
  }
  let cube = root.cube;
  let next = new State(), other = new State();
  for (const m of moves) {
    cube = apply(cube, m, next);
    [next, other] = [other, next];
  }
  let cp = cpOf(cube), ep = epOf(cube), sp = spOf(cube);
  let distance = sCpSp[cp * SP_N + sp];
  while (distance > 0) {
    for (const m of P2_MOVES) {
      const nc = cpMove[cp * N_MOVES + m], ns = spMove[sp * N_MOVES + m];
      if (sCpSp[nc * SP_N + ns] !== distance - 1) continue;
      moves.push(m);
      cp = nc;
      sp = ns;
      ep = epMove[ep * N_MOVES + m];
      distance--;
      break;
    }
  }
  restoreEdges(ep, moves);
  return moves;
}

const VIEW_BUDGET = 4_000_000;
const PREMOVE_BUDGET = 230_000;
const DOUBLE_BUDGET = 22_000;
function prepend(cube: State, m: number, out: State): void {
  const move = MOVES[m];
  for (let i = 0; i < 8; i++) {
    const piece = cube.cp[i];
    out.cp[i] = move.cp[piece];
    out.co[i] = (cube.co[i] + move.co[piece]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const piece = cube.ep[i];
    out.ep[i] = move.ep[piece];
    out.eo[i] = cube.eo[i] ^ move.eo[piece];
  }
}

// For a fixed C, the coordinates of P*C depend only on the three
// phase-one coordinates of P. Precompute the three independent maps.
function suffixProjections(cube: State): [Uint16Array, Uint16Array, Uint16Array] {
  const twist = new Uint16Array(TW_N), flip = new Uint16Array(FL_N), slice = new Uint16Array(SL_N);
  const co = new Uint8Array(8), eo = new Uint8Array(12);
  for (let tw = 0; tw < TW_N; tw++) {
    twistTo(tw, co);
    let rank = 0;
    for (let i = 6; i >= 0; i--) rank = 3 * rank + (co[cube.cp[i]] + cube.co[i]) % 3;
    twist[tw] = rank;
  }
  for (let fl = 0; fl < FL_N; fl++) {
    flipTo(fl, eo);
    let rank = 0;
    for (let i = 10; i >= 0; i--) rank = 2 * rank + (eo[cube.ep[i]] ^ cube.eo[i]);
    flip[fl] = rank;
  }
  for (let sl = 0; sl < SL_N; sl++) {
    let mask = 0;
    for (let i = 0; i < 12; i++) if ((SLICE_MASK[sl] >>> cube.ep[i]) & 1) mask |= 1 << i;
    slice[sl] = MASK_SLICE[mask];
  }
  return [twist, flip, slice];
}

function collectSuffixViews(views: View[], length: number, maxStart: number): View[] {
  const result: View[] = [];
  const suffix = new Array<number>(length);
  const a = new State(), b = new State();
  for (const v of views) {
    const [twist, flip, slice] = suffixProjections(v.cube);
    function visit(tw: number, fl: number, sl: number, at: number, last: number): void {
      if (at === length) {
        const t = twist[tw], f = flip[fl], s = slice[sl];
        if (sTwSl[t * SL_N + s] > maxStart || sFlSl[f * SL_N + s] > maxStart ||
            sTwFl[t * FL_N + f] > maxStart) return;
        const minDepth = p1h(t, f, s);
        if (minDepth > maxStart) return;
        let cube = v.cube, next = a;
        for (let i = length - 1; i >= 0; i--) {
          prepend(cube, suffix[i], next);
          cube = next;
          next = next === a ? b : a;
        }
        result.push({
          cube: v.cube, cp: cpOf(cube), lazy: true,
          axis: v.axis, inverted: v.inverted, suffix: suffix.slice(), tw: t, fl: f, sl: s,
          minDepth, nodes: 0,
        });
        return;
      }
      const t = tw * N_MOVES, f = fl * N_MOVES, s = sl * N_MOVES;
      const options = at === 0 ? PREMOVES : P1_NEXT[last];
      for (let i = 0; i < options.length; i++) {
        const m = options[i];
        suffix[at] = m;
        visit(twMove[t + m], flMove[f + m], slMove[s + m], at + 1, faceOf(m));
      }
    }
    visit(0, 0, SL_SOLVED, 0, NO_FACE);
  }
  return result;
}

// Search the broad candidate sets as a stream. Coordinates exclude almost
// all suffixes, and only phase-one hits with a feasible tail replay cubies.
interface FinishQuota {
  nodes: number;
  suffixes: number;
}

function searchSuffixStream(views: View[], length: number, distance: number,
  quota: FinishQuota, each: number, enough: number): void {
  const suffix = new Array<number>(length);
  const perAxis = Math.ceil(quota.nodes / views.length);
  for (const root of views) {
    if (quota.nodes <= 0 || quota.suffixes <= 0 || (best && best.length <= enough)) break;
    const [twist, flip, slice] = suffixProjections(root.cube);
    const candidate = { ...root, suffix, lazy: true };
    const rankMap = new Int32Array(CP_N).fill(-1);
    const corners = new Uint8Array(8), mapped = new Uint8Array(8);
    let axisLeft = perAxis;
    function visit(tw: number, fl: number, sl: number, at: number, last: number): void {
      if (at === length) {
        quota.suffixes--;
        const t = twist[tw], s = slice[sl];
        if (sTwSl[t * SL_N + s] > distance) return;
        const f = flip[fl];
        if (sFlSl[f * SL_N + s] > distance || sTwFl[t * FL_N + f] > distance) return;
        const orbit = phaseOneOrbit(t, f, s);
        if (exactDistance(orbit >>> 3) !== distance) return;
        let cp = 0;
        for (const m of suffix) cp = cpMove[cp * N_MOVES + m];
        if (rankMap[cp] < 0) {
          permUnrank(cp, 8, FACT, corners);
          for (let i = 0; i < 8; i++) mapped[i] = corners[root.cube.cp[i]];
          rankMap[cp] = permRank(mapped, 8, FACT);
        }
        candidate.cp = rankMap[cp];
        view = candidate;
        work = 0;
        workLimit = Math.min(each, axisLeft, quota.nodes);
        shortestP1(t, f, s, candidate.cp, distance, NO_FACE, 0, orbit);
        axisLeft -= work;
        quota.nodes -= work;
        return;
      }
      const t = tw * N_MOVES, f = fl * N_MOVES, s = sl * N_MOVES;
      const options = at === 0 ? PREMOVES : P1_NEXT[last];
      for (let i = 0; i < options.length && axisLeft > 0 && quota.nodes > 0 && quota.suffixes > 0; i++) {
        const m = options[i];
        suffix[at] = m;
        visit(twMove[t + m], flMove[f + m], slMove[s + m], at + 1, faceOf(m));
        if (best && best.length <= enough) return;
      }
    }
    visit(0, 0, SL_SOLVED, 0, NO_FACE);
  }
}
// Enumerate every shortest phase-one path in the clipped region. The
// descent masks on depths 2..7 make late, shallow probes cheap.
function shortestP1(tw: number, fl: number, sl: number, cp: number, left: number, last: number, at: number, orbit: number): void {
  if (work >= workLimit) return;
  work++;
  if (left === 0) {
    probeTail(at, last, cp);
    return;
  }
  if (left === 1) {
    let moves = TW_HIT[tw] & FL_HIT[fl] & SL_HIT[sl] & NON_PHASE_TWO_MASK & P1_MASK[last];
    while (moves !== 0 && work < workLimit) {
      const m = 31 - Math.clz32(moves & -moves);
      moves &= moves - 1;
      work++;
      P1_PATH[at] = m;
      probeTail(at + 1, faceOf(m), cpMove[cp * N_MOVES + m]);
    }
    return;
  }
  let allowed = P1_MASK[last];
  if (left <= 7) {
    const signs = MOVE_SIGN[orbit & 7];
    let descent = descentMoves[descentSlot(orbit >>> 3)] & MASK_MOVES;
    let mask = 0;
    while (descent !== 0) {
      const m = 31 - Math.clz32(descent & -descent);
      descent &= descent - 1;
      mask |= 1 << signs[m];
    }
    allowed &= mask;
  }

  const t = tw * N_MOVES, f = fl * N_MOVES, s = sl * N_MOVES, c = cp * N_MOVES;
  while (allowed !== 0 && work < workLimit) {
    const m = 31 - Math.clz32(allowed & -allowed);
    allowed &= allowed - 1;
    const nt = twMove[t + m], nf = flMove[f + m], ns = slMove[s + m];
    const next = left === 2 ? 0 : phaseOneOrbit(nt, nf, ns);
    if (left > 7 && exactDistance(next >>> 3) !== left - 1) continue;
    P1_PATH[at] = m;
    shortestP1(nt, nf, ns, cpMove[c + m], left - 1, faceOf(m), at + 1, next);
  }
}

const PREMOVES = ALL_MOVES.filter(m => !IN_PHASE_TWO[m]);

function searchViews(views: View[], perView: number, phaseOneLimit: number): number[] | null {
  let minDepth = Infinity;
  for (const v of views) minDepth = Math.min(minDepth, v.minDepth);
  for (let d1 = minDepth; d1 <= phaseOneLimit && d1 < (best?.length ?? Infinity); d1++) {
    for (const candidate of views) {
      if (d1 < candidate.minDepth || candidate.nodes >= perView) continue;
      view = candidate;
      work = 0;
      workLimit = Math.min(baseLeft, perView - view.nodes);
      phaseOne(view.tw, view.fl, view.sl, d1, NO_FACE, 0);
      view.nodes += work;
      baseLeft -= work;
      if (baseLeft <= 0 || (best && best.length <= 16)) return best;
    }
  }
  return best;
}

function solveInitial(views: View[]): number[] {
  best = null;
  baseLeft = BASE_QUOTA;
  const direct = searchViews(views, VIEW_BUDGET, 14);
  if (direct && direct.length <= 16) return direct;

  const single = views.flatMap(v => PREMOVES.map(m =>
    makeView(mul(MOVES[m], v.cube), v.axis, v.inverted, [m])));
  const solution = searchViews(single, PREMOVE_BUDGET, 12);
  if (solution && solution.length <= 16) return solution;

  // Longer suffixes use progressively tighter entry bounds.
  const stages = [
    [2, 10, DOUBLE_BUDGET, 12],
    [3, 8, 4000, 10],
    [4, 8, 850, 9],
    [5, 7, 850, 8],
  ];
  for (const [length, start, limit, depth] of stages) {
    if (baseLeft <= 0) break;
    const result = searchViews(collectSuffixViews(views, length, start), limit, depth);
    if (result && result.length <= 16) return result;
  }
  return best ?? constructiveSolution(views[0]);
}

interface Instance {
  id: string;
  views: View[];
  solution: number[];
}

function improveBatch(instances: Instance[], length: number, distance: number,
  each: number, quota: FinishQuota, enough: number): void {
  const pending = instances.filter(instance => instance.solution.length > enough);
  pending.sort((a, b) => b.solution.length - a.solution.length);
  for (let i = 0; i < pending.length && quota.nodes > 0 && quota.suffixes > 0; i++) {
    const instance = pending[i];
    const share = {
      nodes: Math.floor(quota.nodes / (pending.length - i)),
      suffixes: Math.floor(quota.suffixes / (pending.length - i)),
    };
    const nodes = share.nodes, suffixes = share.suffixes;
    best = instance.solution;
    searchSuffixStream(instance.views, length, distance, share, each, enough);
    instance.solution = best;
    quota.nodes -= nodes - share.nodes;
    quota.suffixes -= suffixes - share.suffixes;
  }
}

const FACE = 'URFDLB';
function toText(seq: number[]): string {
  return seq.map((m) => FACE[faceOf(m)] + (m % 3 === 1 ? '2' : m % 3 === 2 ? "'" : '')).join(' ');
}

// facelet string -> cubie state
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function fromFacelets(s: string): State {
  const cp = new Uint8Array(8), co = new Uint8Array(8), ep = new Uint8Array(12), eo = new Uint8Array(12);
  for (let i = 0; i < 8; i++) {
    const f = CORNER_FACELET[i];
    const c = [s[f[0]], s[f[1]], s[f[2]]];
    let found = -1, ori = 0;
    for (let j = 0; j < 8 && found < 0; j++) {
      const t = CORNER_COLOR[j];
      for (let o = 0; o < 3; o++) {
        if (c[0] === t[o] && c[1] === t[(o + 1) % 3] && c[2] === t[(o + 2) % 3]) { found = j; ori = (3 - o) % 3; break; }
      }
    }
    cp[i] = found; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const f = EDGE_FACELET[i];
    const a = s[f[0]], b = s[f[1]];
    let found = -1, ori = 0;
    for (let j = 0; j < 12; j++) {
      const t = EDGE_COLOR[j];
      if (a === t[0] && b === t[1]) { found = j; ori = 0; break; }
      if (a === t[1] && b === t[0]) { found = j; ori = 1; break; }
    }
    ep[i] = found; eo[i] = ori;
  }
  return new State(cp, co, ep, eo);
}

// ---------------------------------------------------------------------------
// main
const ROTATIONS = [rotationMap(1), rotationMap(2)];
// The process driver supplies the mounted paths. The container uses /input
// and /output directly.
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
buildMoveTables();
buildPruning();
buildCornerEdgePruning();
buildCornerOnly();
buildExactPhaseOne();
buildGoalMasks();

const instances: Instance[] = [];
for (const id of readdirSync(INPUT).sort()) {
  const facelets = readFileSync(join(INPUT, id, 'cube.txt'), 'utf8').trim();
  const views = makeViews(facelets);
  instances.push({ id, views, solution: solveInitial(views) });
}

improveBatch(instances, 6, 8, 220, { nodes: 30_000_000, suffixes: 39_000_000 }, 17);
improveBatch(instances, 5, 9, 350, { nodes: 20_000_000, suffixes: 3_500_000 }, 17);

for (const { id, solution } of instances) {
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), toText(solution) + '\n');
}
