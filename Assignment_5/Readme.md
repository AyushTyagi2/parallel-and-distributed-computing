# Assignment 5 — MPI Collective Communication Algorithms

## How to Read This README

Each section explains one algorithm by answering three questions:
1. **What does it do?** — the goal of the collective operation
2. **How does it work?** — step-by-step with diagrams tied directly to the code
3. **Why does the code look the way it does?** — every non-obvious line explained

All examples assume **P = 8 processes** (ranks 0–7) to match the benchmark setup.

---

## Common Benchmarking Structure

Every program follows this identical pattern:

```c
#define MAX_MSG_SIZE (1<<22)   // 4 MB — largest message tested
#define ITERS  100             // timed iterations
#define WARMUP  10             // thrown away (warms up caches, network buffers)

for (int msg = 8; msg <= MAX_MSG_SIZE; msg *= 2) {  // 8B, 16B, 32B ... 4MB (20 sizes)
    int count = msg / sizeof(double);               // number of doubles in the buffer

    // warmup: run the algorithm but don't time it
    for (int i = 0; i < WARMUP; i++) collective_op(...);

    MPI_Barrier(MPI_COMM_WORLD);      // synchronise all processes before the clock starts
    double start = MPI_Wtime();

    for (int i = 0; i < ITERS; i++) collective_op(...);

    MPI_Barrier(MPI_COMM_WORLD);      // wait for the last process to finish
    double end = MPI_Wtime();

    if (rank == 0)
        printf("%d,%f\n", msg, (end - start) / ITERS);   // average time per call
}
```

**Why two `MPI_Barrier` calls?**
Without them, fast processes would start the next iteration while slow ones are still in the previous one, making the measured time meaningless. The barriers force every process to reach the same point before the clock starts and stops.

**Why warmup?**
The first few calls are slower because of cold CPU caches, OS page faults, and MPI internal buffer allocation. Discarding them gives stable measurements.

---

## Q1 — AllReduce

**Goal:** Every process contributes a buffer of values. After the call, every process holds the element-wise sum across all processes.

```
Before:  rank 0 has [1.0, 2.0],  rank 1 has [3.0, 4.0],  rank 2 has [5.0, 6.0] ...
After:   every rank has [sum_of_all_element_0, sum_of_all_element_1]
```

---

### Algorithm 1 — Recursive Doubling (`allreduce_recursive_doubling.c`)

**The idea:** In each step, pair up processes that are `2^step` apart (using XOR on their ranks), exchange the full buffer, and add the received data into your own buffer. After `log₂(P) = 3` steps, every process has seen data from every other process and holds the global sum.

**Step-by-step with P = 8:**

```
Step 0 (partner = rank XOR 1):   0↔1   2↔3   4↔5   6↔7    (distance 1)
Step 1 (partner = rank XOR 2):   0↔2   1↔3   4↔6   5↔7    (distance 2)
Step 2 (partner = rank XOR 4):   0↔4   1↔5   2↔6   3↔7    (distance 4)
```

After step 0: ranks 0 and 1 each hold sum(0,1). Ranks 2,3 hold sum(2,3). Etc.
After step 1: rank 0 holds sum(0,1,2,3). Rank 4 holds sum(4,5,6,7). Etc.
After step 2: every rank holds sum(0,1,2,3,4,5,6,7). Done.

**Code walkthrough:**

```c
for (int step = 0; (1 << step) < size; step++) {
    // (1 << step) is 1, 2, 4 for step=0,1,2
    // loop runs exactly log2(size) times

    int partner = rank ^ (1 << step);
    // XOR flips the bit at position `step`
    // rank=0 (000), step=0: partner = 001 = 1  ✓
    // rank=0 (000), step=1: partner = 010 = 2  ✓
    // rank=0 (000), step=2: partner = 100 = 4  ✓
    // rank=3 (011), step=0: partner = 010 = 2  ✓ (XOR flips bit 0)

    MPI_Sendrecv(buffer, count, MPI_DOUBLE, partner, 0,
                 temp,   count, MPI_DOUBLE, partner, 0,
                 comm, MPI_STATUS_IGNORE);
    // Send my buffer to partner AND receive partner's buffer simultaneously.
    // MPI_Sendrecv avoids deadlock: both sides post send+receive at the same time.

    for (int i = 0; i < count; i++)
        buffer[i] += temp[i];
    // Accumulate: add what we received into our own buffer
}
```

**Why XOR works for pairing:** XOR with `(1 << step)` toggles exactly one bit. Since each bit position is toggled once across all steps, and every process toggles the same bit at the same step, pairings are always symmetric — if rank A's partner is rank B at step S, then rank B's partner is also rank A at step S. This guarantees both sides of each `MPI_Sendrecv` always match up.

**Complexity:** 3 steps, each transferring the full buffer. Total data sent per process: `3 × n` bytes.

---

### Algorithm 2 — Ring AllReduce (`allreduce_ring.c`)

**The idea:** Split the buffer into P equal chunks. Run two phases:
- **Phase 1 (Reduce-Scatter):** Rotate partial sums around the ring. After P-1 steps, each process holds the fully-reduced result for exactly one chunk.
- **Phase 2 (AllGather):** Rotate the fully-reduced chunks around the ring. After P-1 more steps, every process has all chunks.

**Phase 1 with P = 4, buffer = [A, B, C, D] (one chunk each):**

```
Initial:  rank 0:[A0,B0,C0,D0]  rank 1:[A1,B1,C1,D1]  rank 2:[A2,B2,C2,D2]  rank 3:[A3,B3,C3,D3]

Step 0: each rank sends its own chunk rightward, accumulates received chunk
  rank 0 sends D0→rank1, receives C3 from rank3: chunk[3] becomes C0+C3

After P-1=3 steps: each rank holds the fully reduced result for one designated chunk
  rank 0 holds sum(D), rank 1 holds sum(A), rank 2 holds sum(B), rank 3 holds sum(C)
```

**Code walkthrough — Phase 1:**

```c
int chunk = count / size;   // size of each piece
// ⚠ if count < size, chunk=0 and the function returns early — ring fails for tiny messages

int left  = (rank - 1 + size) % size;   // neighbour to the left
int right = (rank + 1) % size;          // neighbour to the right

for (int step = 0; step < size - 1; step++) {

    int send_index = ((rank - step + size) % size) * chunk;
    // Step 0: rank 0 sends its own chunk (position 0).
    // Step 1: rank 0 sends the chunk it received last step.
    // The position walks one step back each round.

    int recv_index = ((rank - step - 1 + size) % size) * chunk;
    // One position further back in the ring than what we sent.

    MPI_Sendrecv(&buffer[send_index], chunk, MPI_DOUBLE, right, 0,
                 temp,               chunk, MPI_DOUBLE, left,  0,
                 comm, MPI_STATUS_IGNORE);

    for (int i = 0; i < chunk; i++)
        buffer[recv_index + i] += temp[i];   // accumulate into received slot
}
```

**Phase 2 (AllGather):** Identical loop but without accumulation — now distributing fully-reduced chunks:

```c
for (int step = 0; step < size - 1; step++) {
    int send_index = ((rank - step + size) % size) * chunk;
    int recv_index = ((rank - step - 1 + size) % size) * chunk;

    MPI_Sendrecv(&buffer[send_index], chunk, MPI_DOUBLE, right, 0,
                 &buffer[recv_index], chunk, MPI_DOUBLE, left,  0,
                 comm, MPI_STATUS_IGNORE);
    // No += accumulation here — data written directly into buffer
}
```

**Complexity:** 2×(P-1) = 14 steps, each sending n/P bytes. Total data per process: `2×(P-1)×(n/P) ≈ 2n` bytes. This is **bandwidth-optimal** — you cannot do AllReduce while sending less total data than 2n.

**Why Ring beats Recursive Doubling for large messages:** RD sends `n` bytes per step × 3 steps = `3n` total. Ring sends `n/8` bytes per step × 14 steps = `1.75n` total. At large message sizes, total bytes dominates, so Ring wins. At small messages, Ring's 14 steps cost more latency than RD's 3 steps, so RD wins. The crossover in the benchmark data is around 64–128 KB.

---

### Algorithm 3 — MPI_Allreduce wrapper (`allreduce_rs_ag.c`)

```c
MPI_Allreduce(MPI_IN_PLACE, buffer, count, MPI_DOUBLE, MPI_SUM, comm);
```

This is the **library baseline**. `MPI_IN_PLACE` means the input and output buffer are the same — no separate send buffer needed. The MPI library internally chooses the best algorithm for the message size (Recursive Doubling for small, Ring for large). Used to compare against custom implementations and verify correctness direction.

---

## Q2 — AllGather

**Goal:** Each process starts with its own local data. After the call, every process has a buffer containing every other process's data concatenated in rank order. No reduction (addition) happens — it is purely collection and distribution.

```
Before:  rank 0 has [A],  rank 1 has [B],  rank 2 has [C],  rank 3 has [D]
After:   every rank has [A, B, C, D]
```

---

### Algorithm 1 — Ring AllGather (`allgather_ring.c`)

**The idea:** Each process places its own data in the correct position of the output buffer. Then in each step, pass whatever you received last time to your right neighbour, and receive from your left. After P-1 steps, everyone has all data.

**With P = 4, one element each:**

```
Initial: rank 0 recvbuf=[A,_,_,_]   rank 1=[_,B,_,_]   rank 2=[_,_,C,_]   rank 3=[_,_,_,D]

Step 0:  each rank sends its own slot rightward, receives into the slot to the left
  rank 0: sends A→rank1, receives D from rank3   →  [A,_,_,D]
  rank 1: sends B→rank2, receives A from rank0   →  [A,B,_,_]

Step 1:  pass the just-received slot along
  rank 0: sends D→rank1, receives C from rank3   →  [A,_,C,D]

Step 2 (final): all ranks have [A,B,C,D]
```

**Code walkthrough:**

```c
memcpy(recvbuf + rank * count, sendbuf, count * sizeof(double));
// Place own data in the correct slot first

for (int step = 0; step < size - 1; step++) {

    int send_index = (rank - step + size) % size;
    // Step 0: send from position rank (my own data)
    // Step 1: send from position rank-1 (what I just received)
    // Position walks one step back each round

    int recv_index = (rank - step - 1 + size) % size;
    // One position further back than what we're sending

    MPI_Sendrecv(recvbuf + send_index * count, count, MPI_DOUBLE, right, 0,
                 recvbuf + recv_index * count, count, MPI_DOUBLE, left,  0,
                 comm, MPI_STATUS_IGNORE);
    // Send to the right, receive from the left.
    // No accumulation — place data directly into recvbuf.
}
```

**Complexity:** P-1 = 7 steps, each sending `count` elements. Total data per process: `(P-1) × n`.

---

### Algorithm 2 — Recursive Doubling AllGather (`allgather_rd.c`)

**The idea:** Same XOR-partner pairing as AllReduce RD, but instead of adding, you exchange ever-growing blocks of already-gathered data. In step 0, exchange 1 block (your own data). In step 1, exchange 2 blocks. In step 2, exchange 4 blocks. After 3 steps, everyone has all 8 blocks.

**With P = 8:**

```
After own copy:  each rank has 1 block (their own data)

Step 0: exchange 1 block with XOR-1 partner
  rank 0 ↔ rank 1: each gets blocks {0,1}

Step 1: exchange 2 blocks with XOR-2 partner
  rank 0 ↔ rank 2: each gets blocks {0,1,2,3}

Step 2: exchange 4 blocks with XOR-4 partner
  rank 0 ↔ rank 4: each gets all 8 blocks {0..7}
```

**Code walkthrough:**

```c
int block_size = count;  // starts at 1 block, doubles each step

for (int step = 0; (1 << step) < size; step++) {

    int partner = rank ^ (1 << step);   // XOR partner

    int send_offset = (rank    >> step) << step;
    int recv_offset = (partner >> step) << step;
    // These compute the starting block index for what we send and receive.
    // (rank >> step) << step zeroes out the lower `step` bits of rank,
    // giving the "base" of the current block group.
    //
    // Example: step=1, rank=1 (binary 001)
    //   send_offset: (001>>1)=000, <<1 = 000 → position 0
    //   partner = 1 XOR 2 = 3 (011)
    //   recv_offset: (011>>1)=001, <<1 = 010 → position 2
    //   So rank 1 sends recvbuf[0..1] and receives into recvbuf[2..3]

    MPI_Sendrecv(recvbuf + send_offset * count, block_size, MPI_DOUBLE, partner, 0,
                 recvbuf + recv_offset * count, block_size, MPI_DOUBLE, partner, 0,
                 comm, MPI_STATUS_IGNORE);

    block_size *= 2;   // next step exchanges twice as much data
}
```

**Why `(rank >> step) << step`?** This rounds rank down to the nearest multiple of `2^step`. It finds the start of the block group this process belongs to at this step. Both partners in an XOR pair belong to different halves of the same group — each has one half and sends it to get the other half.

**Complexity:** 3 steps. Ring takes 7 equal steps of n bytes; RD takes 3 steps of growing size (n, 2n, 4n). RD wins on latency (3 vs 7 round trips). Ring wins on sustained bandwidth at large n. Crossover observed at ~8–16 KB in benchmark data.

---

## Q3 — Reduce

**Goal:** All processes contribute data. Only root (rank 0) receives the global sum. Other processes do not need the result.

```
Before:  rank 0:[A0], rank 1:[A1], rank 2:[A2] ... rank 7:[A7]
After:   rank 0 has [A0+A1+A2+...+A7],   ranks 1-7 unchanged
```

---

### Algorithm 1 — Binomial Tree (`reduce_binomial.c`)

**The idea:** Organise processes into a virtual binary tree. In each step, half the active processes send their data to a parent and go idle. The other half receive and accumulate. After `log₂(P)` steps, rank 0 holds the total sum.

**Tree with P = 8:**

```
Step 0: odd ranks send to rank-1, then exit
  1→0,  3→2,  5→4,  7→6

Step 1: ranks divisible by 4 send to rank-2 below them
  2→0,  6→4

Step 2: ranks divisible by 8 send to rank-4 below
  4→0

Result: rank 0 has sum of all
```

**Code walkthrough:**

```c
for (int step = 0; (1 << step) < size; step++) {

    if (rank % (1 << (step + 1)) == 0) {
        // RECEIVER at this step.
        // step=0: divisible by 2  → ranks 0,2,4,6
        // step=1: divisible by 4  → ranks 0,4
        // step=2: divisible by 8  → rank 0

        int src = rank + (1 << step);
        // step=0, rank=0: src = 1  (rank 1 sends to rank 0)
        // step=1, rank=0: src = 2  (rank 2 sends to rank 0)
        // step=2, rank=0: src = 4  (rank 4 sends to rank 0)

        if (src < size) {           // guard: skip if sender doesn't exist (handles non-power-of-2)
            MPI_Recv(temp, count, MPI_DOUBLE, src, 0, comm, MPI_STATUS_IGNORE);
            for (int i = 0; i < count; i++)
                buffer[i] += temp[i];
        }

    } else {
        // SENDER at this step.
        int dst = rank - (1 << step);  // send to the receiver below me

        MPI_Send(buffer, count, MPI_DOUBLE, dst, 0, comm);
        break;   // ← CRITICAL: exit the loop after sending
        // Once you've sent your data up the tree, you're done.
        // Without break, this rank would try to participate in later steps
        // where it has no partner, causing a deadlock.
    }
}
```

**Complexity:** `log₂(P)` = 3 steps. Latency-optimal.

---

### Algorithm 2 — Pipelined Reduce (`reduce_pipelined.c`)

**The idea:** Identical binomial tree structure, but split the buffer into chunks of `CHUNK_SIZE = 8192` elements and process each chunk through the full tree independently.

```c
int chunks = (count + CHUNK_SIZE - 1) / CHUNK_SIZE;  // ceiling division

for (int c = 0; c < chunks; c++) {
    int offset = c * CHUNK_SIZE;
    int chunk  = CHUNK_SIZE;
    if (offset + chunk > count)
        chunk = count - offset;   // last chunk may be smaller

    // Run the full binomial tree for just this one chunk
    for (int step = 0; (1 << step) < size; step++) {
        if (rank % (1 << (step + 1)) == 0) {
            int src = rank + (1 << step);
            if (src < size) {
                double *temp = malloc(chunk * sizeof(double));  // ⚠ inside loop — see note
                MPI_Recv(temp, chunk, MPI_DOUBLE, src, 0, comm, MPI_STATUS_IGNORE);
                for (int i = 0; i < chunk; i++)
                    buffer[offset + i] += temp[i];
                free(temp);
            }
        } else {
            int dst = rank - (1 << step);
            MPI_Send(buffer + offset, chunk, MPI_DOUBLE, dst, 0, comm);
            break;
        }
    }
}
```

**Why pipelining helps conceptually:** While chunk 1 is being reduced at the upper levels of the tree (near rank 0), the leaf processes can already start sending chunk 2 at the bottom of the tree. This overlap hides latency for large buffers.

**Known implementation bug:** `malloc` is called inside the inner loop — once per chunk per tree step. At 4 MB with `CHUNK_SIZE=8192`, that is `64 chunks × 3 steps = 192` malloc/free pairs per call. This overhead makes the pipelined version 2.7× *slower* than binomial at 4 MB. Moving `temp` allocation outside both loops would fix it. This is an implementation inefficiency, not an inherent property of the algorithm.

---

## Q4 — Gather

**Goal:** Each process has local data. Root (rank 0) collects everyone's data into one large contiguous buffer. Unlike AllGather, only root ends up with the full data.

```
Before:  rank 0:[A], rank 1:[B], rank 2:[C] ... rank 7:[H]
After:   rank 0 has [A,B,C,D,E,F,G,H],   ranks 1-7 unchanged
```

---

### Algorithm 1 — Linear Gather (`gather_linear.c`)

**The idea:** Root receives from everyone one at a time. Non-root processes each send once and are done.

```c
if (rank == root) {
    memcpy(recvbuf + rank * count, sendbuf, count * sizeof(double));
    // Root copies its own data first

    for (int i = 0; i < size; i++) {
        if (i != root)
            MPI_Recv(recvbuf + i * count, count, MPI_DOUBLE, i, 0, comm, MPI_STATUS_IGNORE);
        // Root receives from each process sequentially, one at a time.
        // recvbuf layout: [rank0_data | rank1_data | ... | rank7_data]
    }
} else {
    MPI_Send(sendbuf, count, MPI_DOUBLE, root, 0, comm);
    // Non-root: send once and finish immediately
}
```

**Problem:** Root has a sequential bottleneck — it processes P-1 receives one at a time. All other processes finish their single send and then idle while root works through the queue. Complexity: P-1 = 7 serial steps at root.

---

### Algorithm 2 — Binomial Tree Gather (`gather_binomial.c`)

**The idea:** Mirror image of binomial reduce, but instead of summing, processes forward their raw data up the tree. Each node accumulates data from its subtree and passes it upward.

```c
double *buffer = malloc(count * size * sizeof(double));
// Every process allocates space for ALL data — needed to temporarily store subtree results

memcpy(buffer + rank * count, sendbuf, count * sizeof(double));
// Place own data in the correct position

for (int step = 0; (1 << step) < size; step++) {

    if (rank % (1 << (step + 1)) == 0) {
        // RECEIVER
        int src = rank + (1 << step);
        if (src < size)
            MPI_Recv(buffer + src * count,
                     count * (1 << step),    // ← grows each step!
                     MPI_DOUBLE, src, 0, comm, MPI_STATUS_IGNORE);
        // Step 0: receive 1 block (just rank src's own data)
        // Step 1: receive 2 blocks (src and its step-0 child)
        // Step 2: receive 4 blocks (an entire half-subtree)

    } else {
        // SENDER
        int dst = rank - (1 << step);
        MPI_Send(buffer + rank * count,
                 count * (1 << step),   // ← send everything gathered so far
                 MPI_DOUBLE, dst, 0, comm);
        break;
        // Send your data plus all data from your children below you
    }
}

if (rank == 0)
    memcpy(recvbuf, buffer, count * size * sizeof(double));
```

**Why does send/recv size grow?** At step 0, rank 1 sends only its own 1 block to rank 0. At step 1, rank 2 sends 2 blocks — its own data plus rank 3's data which it received at step 0. At step 2, rank 4 sends 4 blocks. Each node forwards its entire gathered subtree. The size doubles because the subtree doubles each step.

**Complexity:** `log₂(P)` = 3 steps, parallelising the collection across the tree.

---

### Algorithm 3 — Pipelined Gather (`gather_pipelined.c`)

**The idea:** Flat tree (same as Linear), but split the message into chunks and process one chunk at a time. Root collects chunk `c` from all processes before moving to chunk `c+1`.

```c
for (int c = 0; c < chunks; c++) {
    int offset = c * CHUNK_SIZE;
    int chunk  = (offset + CHUNK_SIZE > count) ? count - offset : CHUNK_SIZE;

    if (rank == 0) {
        memcpy(recvbuf + offset, sendbuf + offset, chunk * sizeof(double));
        // Copy root's own chunk of this size

        for (int i = 1; i < size; i++)
            MPI_Recv(recvbuf + i * count + offset, chunk, MPI_DOUBLE, i, 0, comm, MPI_STATUS_IGNORE);
        // Receive this specific chunk from every other process sequentially

    } else {
        MPI_Send(sendbuf + offset, chunk, MPI_DOUBLE, 0, 0, comm);
        // Send only this chunk to root, then move on to the next
    }
}
```

**Why this helps for large messages:** Root starts writing chunk 0 to memory while the network is already carrying chunk 1 from other processes. Memory bandwidth is used more steadily rather than in one large burst. At very large messages (≥ 2 MB in benchmark data) this beats binomial because binomial's growing block sizes create a single large transfer bottleneck in the final step.

---

## Q5 — Reduce-Scatter

**Goal:** All processes share a large buffer of `P × count` elements. After the call, each process holds only the fully-reduced sum of its own designated `count`-element segment. It is the exact inverse of AllGather.

```
Before:  all ranks have full buffer [seg0 | seg1 | seg2 | ... | seg7]  (P×count elements)
After:   rank 0 holds sum(seg0), rank 1 holds sum(seg1), ..., rank 7 holds sum(seg7)
```

---

### Algorithm 1 — Recursive Halving (`rs_recursive_halving.c`)

**The idea:** The exact inverse of Recursive Doubling AllGather. In each step, split the working buffer in half. Send one half to your XOR partner, receive their half, and accumulate. The block size halves each step. After `log₂(P)` steps, each process holds only the reduced result for its own segment.

**With P = 4, total 4 elements [W, X, Y, Z] (all ranks start with a copy of all 4):**

```
Step 0 (block=2, partner=rank XOR 1):
  rank 0 (< rank 1): sends upper half [Y,Z] to rank 1, receives [W,X] from rank 1
    rank 0 recvbuf[0:2] += [W,X]  →  rank 0 has [W0+W1, X0+X1]
  rank 1 (> rank 0): sends lower half [W,X] to rank 0, receives [Y,Z] from rank 0
    rank 1 recvbuf[2:4] += [Y,Z]  →  rank 1 has [Y0+Y1, Z0+Z1]

Step 1 (block=1, partner=rank XOR 2):
  rank 0 (< rank 2): sends [X0+X1] to rank 2, receives [W2+W3] from rank 2
    rank 0 recvbuf[0] += [W2+W3]  →  rank 0 has [W0+W1+W2+W3]  ← final answer for W
  rank 2: keeps [X0+..+X3]

Final: rank 0=sum(W), rank 1=sum(Z), rank 2=sum(X), rank 3=sum(Y)
```

**Code walkthrough:**

```c
memcpy(recvbuf, buffer, total_count * sizeof(double));
// Each process starts with a full copy of the input

int block = total_count;   // starts as the full buffer, halves each step

for (int step = 0; (1 << step) < size; step++) {

    int partner = rank ^ (1 << step);
    block /= 2;   // halve the working block BEFORE computing offsets

    int send_offset = (rank < partner) ? block : 0;
    // Lower-ranked process sends the UPPER half (second half, offset=block)
    // Higher-ranked process sends the LOWER half (first half, offset=0)

    int recv_offset = (rank < partner) ? 0 : block;
    // Lower-ranked process keeps/receives the LOWER half
    // Higher-ranked process keeps/receives the UPPER half
    // This consistent rule ensures ranks and segments stay aligned after each step

    MPI_Sendrecv(recvbuf + send_offset, block, MPI_DOUBLE, partner, 0,
                 temp,                  block, MPI_DOUBLE, partner, 0,
                 comm, MPI_STATUS_IGNORE);

    for (int i = 0; i < block; i++)
        recvbuf[recv_offset + i] += temp[i];   // accumulate the received half
}

memcpy(buffer, recvbuf + rank * count, count * sizeof(double));
// Extract this rank's final segment from the working buffer
```

**Complexity:** `log₂(P)` = 3 steps. Data per step: `n/2, n/4, n/8` = total `n × (1 - 1/P) ≈ n` bytes per process. This is bandwidth-optimal for Reduce-Scatter.

---

### Algorithm 2 — Pipelined (`rs_pipelined.c`)

**⚠ Important note:** Despite its name, this is **not a correct Reduce-Scatter**. It implements a chunked AllReduce — every process ends up with the fully-reduced result for the entire buffer, not just its own segment. It operates on a `count`-element buffer (not `count × size`).

```c
for (int c = 0; c < chunks; c++) {
    int offset = c * CHUNK_SIZE;

    for (int step = 0; (1 << step) < size; step++) {
        int partner = rank ^ (1 << step);   // same XOR as recursive doubling AllReduce

        double *temp = malloc(chunk * sizeof(double));  // ⚠ malloc in inner loop

        MPI_Sendrecv(buffer + offset, chunk, MPI_DOUBLE, partner, 0,
                     temp,            chunk, MPI_DOUBLE, partner, 0,
                     comm, MPI_STATUS_IGNORE);

        for (int i = 0; i < chunk; i++)
            buffer[offset + i] += temp[i];   // every chunk fully reduced on every process

        free(temp);
    }
}
// Result: every process has the global sum of every element — this is AllReduce, not Reduce-Scatter
```

The XOR-based exchange fully reduces each chunk on every process. There is no scattering. This is equivalent to `allreduce_recursive_doubling.c` applied chunk-by-chunk. The timing comparison with `rs_recursive_halving` is not meaningful because they compute different things and operate on different-sized buffers.

---

## Q6 — Non-Power-of-Two (P = 6)

The same algorithms are re-run with **6 processes** to observe how they behave when P is not a power of 2.

**Which algorithms work correctly at P = 6:**

| Algorithm | Works at P=6? | Reason |
|---|---|---|
| Ring AllGather | ✅ | Uses `(rank ± 1) % size` — works for any P |
| Binomial Reduce | ✅ | The `if (src < size)` guard skips non-existent nodes |
| Pipelined Reduce | ✅ | Same guard as binomial |
| Linear Gather | ✅ | Plain sequential loop — any P |
| Pipelined Gather | ✅ | Chunked flat tree — any P |
| Recursive Doubling AllReduce | ❌ | `rank XOR (1<<step)` can produce partner ≥ 6 (e.g. rank=5, step=1: partner=7 which doesn't exist) → MPI deadlock |
| Recursive Doubling AllGather | ❌ | Same XOR out-of-range issue |
| Recursive Halving Reduce-Scatter | ❌ | Same XOR issue |

This is why Q6 benchmarks include only ring and binomial algorithms — the XOR-based ones are correctly excluded because they would deadlock with 6 processes.

**Performance comparison P=8 vs P=6:**

- **Ring AllGather:** P=6 is consistently ~1.40× faster. Theory: Ring takes `P-1` steps, so speedup = `7/5 = 1.40`. Your data matches this exactly.
- **Binomial Reduce:** Both P=8 and P=6 use `ceil(log₂(P))` = 3 steps, so you'd expect similar times. P=6 is still 1.2–2× faster due to reduced network contention with fewer active processes per step — not the step count itself.

---

## Summary: Which Algorithm to Use When

| Operation | Small (< ~8 KB) | Large (> ~64 KB) |
|---|---|---|
| AllReduce | Recursive Doubling | Ring |
| AllGather | Recursive Doubling | Ring |
| Reduce | Pipelined ≈ Binomial | Binomial (malloc bug aside) |
| Gather | Binomial Tree | Pipelined (≥ 2 MB) |
| Reduce-Scatter | Recursive Halving | Recursive Halving |

**The two fundamental principles behind every crossover:**

1. **Latency-optimal algorithms** (Recursive Doubling, Binomial Tree) minimise the number of communication *steps* (`log₂P`). Each step costs a fixed overhead regardless of message size. These win when messages are small because step count dominates total time.

2. **Bandwidth-optimal algorithms** (Ring, Recursive Halving) minimise the total *bytes transferred* per process. They take more steps but send less data per step. These win when messages are large because data movement dominates total time.

The crossover point — where bandwidth cost overtakes step-count cost — depends on your cluster's latency-to-bandwidth ratio (`α/β`). On the cluster used for these benchmarks, this ratio works out to approximately 84 KB, which is exactly where the AllReduce crossover appears in the data.