# CS336 Assignment 1 — Building a Transformer LM from Scratch

## Training BPE

The crux of training BPE isn't writing a naive version that works. It's combining the right data structures so it still works at scale. A naive version looks like this:

1. **Pre-tokenize.** Split the text into pre-tokens (roughly words) using a fixed rule, such as splitting on whitespace or a regex. Represent each pre-token as a tuple of bytes, e.g. `[(w, o, r, d), (h, e, l, l, o)]`.
2. **Repeat once per merge:**
   1. Count how often each adjacent pair of tokens occurs across all pre-tokens.
   2. Pick the most frequent pair.
   3. Merge that pair everywhere it appears, e.g. `(w, o, r, d)` → `(wo, r, d)`.

The bottleneck is the merge loop: every merge rescans the entire text, so the cost is roughly O(bytes of text × number of merges). For OpenWebText (about 11 GB) with a 32K vocabulary, that's about 11 billion × 32 thousand ≈ **352 trillion** operations. Okay, that's absurd.

### First improvements: parallelism and deduplication

Pre-tokenization is a single O(bytes) pass, and different chunks of the file don't depend on each other, so it parallelizes cleanly. I split the file at document boundaries and ran it across 4 cores.

The bigger win is noticing that the merge loop doesn't need the raw text at all. Pre-tokenization can return a table of **unique pre-token → count**. Instead of storing " the" as a separate tuple every time it appears, I store it once with its count, which turned out to be 72M on OpenWebText. This shrinks 2.47B total pre-tokens to 6.6M unique ones, **about 374x fewer**. With an average unique pre-token length of 9.66 bytes, the deduplicated text is about 6.6M × 9.66 ≈ **64 million bytes**. I'll call this N; it comes back later. Each merge still scans every unique token, so the merge loop costs about 32K merges × 64M bytes ≈ **2 trillion** operations.

That's enough to pass the tests and train a TinyStories tokenizer in 3:50. But on OpenWebText, after an hour there were fewer than 1K merges. For a dataset this size on a $2K Mac, I felt like I should be able to do better.

### Final version: four data structures working together

Each structure answers one question quickly:

| Structure | Maps | Answers |
|---|---|---|
| `words` | word ID → (current tuple, count) | "What does this word look like right now?" |
| `pair_counts` | pair → count | "What's the current count of this pair?" (the source of truth) |
| `pair_to_words` | pair → set of word IDs | "Which words contain this pair?" (an inverted index) |
| heap | (count, pair) entries | "Which pair is most frequent?" |

I build `words`, `pair_counts`, and `pair_to_words` in one pass over the deduplicated pre-tokens, then build the heap from `pair_counts`. Python's `heapq` is a min-heap, and BPE breaks ties by picking the lexicographically *greatest* pair, so each entry is wrapped in a small class that reverses comparison.

Each merge then works like this:

1. **Pop the top of the heap and check that it's current.** Deleting from the middle of a heap is slow, so I never update entries in place. When a count changes, I push a new entry and leave the old one behind. When I pop, I compare against `pair_counts`, and if the entry is stale I discard it and pop again.
2. **Visit only the affected words.** `pair_to_words` gives exactly the words containing the pair. For each one, I rebuild its tuple, register its new pairs in the index, and update `pair_counts`.
3. **Push each changed pair once.** After all the affected words are done, I push one fresh heap entry for every pair whose count changed.

I want to emphasize step 3, even though it seems the most obvious, because getting it wrong is the bug that kept my first run from finishing. My first version pushed to the heap after *each word*. If a pair like `('t', 'h')` appears in 100 affected words, its count changes 100 times in one merge, and I pushed 100 entries when only the last one would ever be valid. After just 100 OpenWebText merges, the heap held **46M** entries. Batching the pushes to once per merge brought that down to **666K**.

### Results

The final version trains the full OpenWebText tokenizer (32K vocab) in **24:52** with a peak of **12.6 GB** of RAM:

| Stage | Time |
|---|---|
| Pre-tokenization (4 cores) | 13:07 |
| Merges (1 core) | 11:25 |
| **Total** | **24:52** |

I think that's pretty unbelievable. My Spotify still freezes when the merges start, though.

#### Why it's so much faster

The deduplicated version still did work on every word for every merge: 32K merges × 6.6M unique pre-tokens ≈ **211 billion** word visits. Most of those visits did nothing, because most words don't contain the pair being merged.

The final version only touches a word when a merge actually happens inside it. And that can't happen very often: every merge inside a word makes it one token shorter, so a 10-byte word can be touched at most 9 times over the entire run, whether you train 10K merges or 32K. Over the whole OpenWebText run, that came to just **36 million** word updates, about **5,900×** fewer than the 211 billion visits. Each update is cheap: rebuild one short tuple (about 10 bytes on average), recount its pairs, and push them onto the heap.

The heap stayed under control too. Every heap entry comes from a word update, and each update re-pushes every pair in the word, so in theory the heap can grow to about L × N ≈ 640M entries, where L ≈ 10 is the average unique pre-token length. In practice, batching pushes once per merge kept it at a peak of about **18M** for the entire run.

In Big-O terms, with N ≈ 64M bytes across unique pre-tokens as before, the deduplicated version costs O(merges × N). The final version costs roughly **O(N log N)**: there are at most N word updates in total, and each one pushes up to L=10 pairs onto the heap at O(log N) each.

My main takeaway is how much creatively combining data structures can matter for performance. In total, I spent about 3 full days working on the tokenizer. Future improvements include:

- **Pushing only the pairs whose counts actually change.** That's just a handful around each merge site, rather than every pair in the word. Storing words as linked lists would make those neighbors cheap to find, and would cut the heap bound from L × N to about 4N. Merging `(b, c)` inside `(a, b, c, d)` only changes four pairs: `(a, b)` and `(c, d)` disappear, and `(a, bc)` and `(bc, d)` appear.
- **Memory optimizations**, such as periodically rebuilding the heap to drop stale entries.
- **Heuristics to predict the next most likely merge.**

---

*A note on metrics:* to get many of the numbers in this post, I did a few reruns. Each run takes about 25 minutes and the extra logging isn't very invasive, so that was pretty easy. But as reruns get more expensive later in the course, I'll need to be more deliberate about which metrics and debugging output I log up front.


## Tokenizer

The tokenizer was much more manageable to build than the BPE trainer. Encoding applies the merges learned in training to new text: pre-tokenize it, then merge each pre-token's bytes in the same order training did.

The naive version loops over the whole merge list for every pre-token, checking whether each merge applies. With 32K merges and an average pre-token length of L ≈ 10, that's about 32K × L checks per word, even though only a handful of those merges can ever apply to it.

I made two changes:

- **Look up merges by pair.** I built a dictionary from each merge pair to its rank (its position in the merge list). For a word, I only look at its adjacent pairs, find the one with the lowest rank, merge it, and repeat until no pair is a known merge. That's about L × L work per word instead of 32K × L, so the cost no longer depends on the number of merges.
- **Cache words I've already encoded.** Real text repeats the same words constantly, so most pre-tokens skip the merge loop entirely after their first appearance.

Together, these took encoding from about **1,100 tokens/s** (roughly 5 KB/s) to about **650,000 tokens/s** (roughly 2.8 MB/s), about **600× faster**. At the naive speed, 10M tokens would take about 2.6 hours; the final version does it in about 15 seconds. Encoding all of OpenWebText's training set, about **2.7 billion tokens**, took roughly **82 minutes** on one core with a peak of **8.6 GB** of memory.

## Building a LM

I put together the building blocks of the LM: linear layers, embeddings, RMSNorm, SwiGLU, RoPE, softmax, scaled dot-product attention, multi-head self-attention, the Transformer block, and the full Transformer LM. I can load weights into the model and run forward passes. The most challenging portion was RoPE, which I leaned heavily on [this blog post](https://fleetwood.dev/posts/you-could-have-designed-SOTA-positional-encoding).

Data flows through the model like this: token embedding → N × (RMSNorm → multi-head self-attention with RoPE → residual → RMSNorm → SwiGLU → residual) → final RMSNorm → LM head.

Below is the overall architecture, from the assignment handout:

![Transformer architecture](images/transformer_diagram.png)

### Where the compute goes

*These configs use GPT-2's sizes (layers, d_model, heads, vocab, context length), but the architecture differs: RMSNorm instead of LayerNorm, RoPE instead of learned position embeddings, SwiGLU instead of a GELU MLP, no biases, and separate embedding and LM-head weights. So the parameter counts won't match the original GPT-2 numbers (e.g., 162M here vs. 124M for GPT-2 small, mostly from the untied LM head).*

**Where the parameters live.** RoPE and softmax have no learnable parameters, so everything comes from these pieces. The last column plugs in the GPT-2 XL config (vocab_size = 50,257, d_model = 1,600, d_ff = 4,288, num_layers = 48):

| Component | Parameters | Count | GPT-2 XL (all layers) |
|---|---|---|---|
| Token embedding | vocab_size × d_model | once | 80.4M |
| **Per Transformer block:** | | × num_layers | |
| ┣ RMSNorm | d_model | | 76.8K |
| ┣ Multi-head self-attention (Q, K, V, O) | 4 × d_model² | | 491.5M |
| ┣ RMSNorm | d_model | | 76.8K |
| ┗ SwiGLU (W₁, W₂, W₃) | 3 × d_model × d_ff | | 988.0M |
| Final RMSNorm | d_model | once | 1.6K |
| LM head | d_model × vocab_size | once | 80.4M |
| **Total** | | | **1.64B (≈ 6.6 GB in fp32)** |

Total = 2·vocab_size·d_model + num_layers·(4·d_model² + 2·d_model + 3·d_model·d_ff) + d_model

**Where the FLOPs come from.** Multiplying an (m × n) matrix by an (n × p) matrix costs 2mnp FLOPs. Only the matrix multiplies are counted: the embedding is a lookup, and norms, RoPE, and softmax are small in comparison. The last column is one forward pass of the GPT-2 XL config (context_length = 1,024, d_model = 1,600, num_layers = 48, d_ff = 8/3 · d_model ≈ 4,267):

| Component | Matrix multiply | Count | GPT-2 XL FLOPs (all layers) |
|---|---|---|---|
| **Per Transformer block:** | | × num_layers | |
| ┣ Attention projections (Q, K, V, O) | (context_length × d_model) · (d_model × d_model) | 4 | 1.007T |
| ┣ Attention scores (QKᵀ), summed over heads | (context_length × d_model) · (d_model × context_length) | 1 | 161.1B |
| ┣ Weighted sum (softmax · V), summed over heads | (context_length × context_length) · (context_length × d_model) | 1 | 161.1B |
| ┣ SwiGLU W₁, W₃ | (context_length × d_model) · (d_model × d_ff) | 2 | 1.342T |
| ┗ SwiGLU W₂ | (context_length × d_ff) · (d_ff × d_model) | 1 | 671.1B |
| LM head | (context_length × d_model) · (d_model × vocab_size) | once | 164.7B |
| **Total** | | | **3.507T** |

**As the model grows, the FFN and projections take over.** Share of forward-pass FLOPs:

| Component | GPT-2 small | GPT-2 medium | GPT-2 large | GPT-2 XL |
|---|---|---|---|---|
| Attention projections (Q, K, V, O) | 19.9% | 24.9% | 27.2% | 28.7% |
| Attention scores (QKᵀ + softmax·V) | 13.3% | 12.5% | 10.9% | 9.2% |
| SwiGLU FFN | 39.8% | 49.9% | 54.5% | 57.4% |
| LM head | 27.1% | 12.7% | 7.4% | 4.7% |
| **Total FLOPs** | **291.6B** | **827.0B** | **1.775T** | **3.507T** |
| **Total parameters** | **162M** | **405M** | **837M** | **1.64B** |

The projections and FFN scale with num_layers × d_model², so they dominate as models get wider and deeper. The LM head starts big because of the 50K vocab, but it isn't repeated per layer and scales only linearly with d_model, so its share collapses.
