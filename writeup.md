# CS336 Assignment 1 Writeup


## 1. Unicode

### 1.1 Understanding Unicode

**(a)** chr(0) returns the NULL unicode character, which Python displays as '\x00'

**(b)** The Python printed representation, print(chr(0)), displays chr(0) as invisible, while its string representation breaks it down into 6 characters, ["'", '\\', 'x', '0', '0', "'"] (or '\x00')

**(c)** print("this is a test" + chr(0) + "string") would look identical to print("this is a teststring"), but they are not equivalent and compare unequal since the first example includes the NULL character, which print() hides.

### 1.2 Unicode Encodings

**(a)** 98% of the webpages use UTF 8 encoding, so for training it might be easier to just use the encoding that your data comes in, instead of having to convert to a new encoding.  Tokenizers use the BPE algorithm, which merge the most common bytes together. In UTF 32, every character from a space to 'A' uses 4 bytes, causing the initial BPE merges to not really add any new information to the data; just remove extra memory.

**(b)** This only works for characters that can be described by a singular UTF 8 byte. For example, this functions works perfect for encoded 'Hello' because each of the 5 characters have 1 byte. On the other hand, encoded "שלום" breaks since its letters are multi byte. Specifically, the function breaks down into an error because it attempts to read each multi byte character as a sequence of seperate characters, despite leading with a 1, indicating it must be part of a multi byte sequence. 

**(c)** bytes([200, 200]). Since 200's 8 bit encoding starts with 11, 200 must be the start of a multibyte unicode character and be followed by a byte starting with 10, which represents the continuation of a mutlibyte character.

---

## 2. BPE Tokenizer

### 2.1 BPE Training on TinyStories

**(a)** a) I was able to bring down the clock time of tokenizing Tiny Stories Train from 8:20 (cprofile run) to 1:29 (2.1 GB) by parallelizing pretokenization and using a heap for tokenization. The longest word in the vocab is ' accomplishment', which fits the theme of kids short stories so makes sense that BPE would merge its bytes into a singular token


**(b)** Yesterday, the biggest bottleneck was reading every single (pair, freq) for each merge. I added basic heuristics to improve its practical time, including adding a precheck looking for specific tokens (enabled me to pass initial speed test case), but for OWT text its obvious I would need to change the overall time complexity. By using a heap and no longer needing to scan over every unique single token in the text per each merge, the new biggest bottleneck comes from pretokenization, which can be further parallelized using better machines.

### 2.2 BPE Training on OpenWebText

**(a)** OpenWebText, 11 GB of internet text, is much noisier than the TinyStories dataset. Total training took just under 25 minutes, 11:25 for serial bpe merging and 13:07 for pretokenization over 4 cores and 12.6 GB of memory. The longest token in the vocab is 'ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ', likely a result of incorrect encoding and decoding across messy internet data. The longest non garbage token is ' disproportionately'.

**(b)** The OpenWebText tokenizer built a much richer vocabulary, despite adding a bunch of garbage tokens compared to the Tiny Stories dataset. Since Tiny Stories consists of kids stories, you see mostly words that kids would understand, while OWT includes more complex themes and words, including ' cryptocurrencies', ' counterterrorism', and noise tokens. The vocabs are a reflection of the data it received.

### 2.3 Tokenizer Experiments

**(a)** The TinyStories compression ratio is 4.04 bytes per token, and OWT's is 4.42 bytes per token. It intuitively makes sense that OWT would have a higher ratio, since its vocabulary has 32K tokens as opposed to TinyStories' 10K.

**(b)** Tokenizing Tiny Stories on the OWT tokenizer changes its compression ratio from 4.04 bytes/token to 3.96 bytes / token. It makes sense that there is not a huge change, since there is the benefit of having more tokens in the OWT tokenizer, while the drawback of the tokenizer not fitting as well to the Tiny Stories Dataset as the OWT Tokenizer. OWT on Tiny Stories tokenizer drops from 4.42 bytes/token to 3.20 bytes / token. This drop is more drastic since OWT is now being tokenized on a smaller amount of tokens (10k instead of 32k) and the tokenizer is trained on different data.

**(c)** Using the OWT vocab and merges, my tokenizer encodes 10M tokens (10M tokens × 4.42 bytes/token ≈ 44.2 MB) about every 15.6 seconds, a throughput of about 2.83 MB/s, so linearly extrapolating to the 825 GB Pile would take 825,000 MB ÷ 2.83 MB/s ≈ 80 hours. This could be cut roughly 4x, to about 20 hours, by parallelizing across 4 cores, which I have not yet implemented. The OWT Train dataset finished in about 1 hour and 20 minutes.

**(d)** All token ids are nonnegative, so I should use uint instead of int, which takes the same space but doubles the positive range. I have 32k unique token ids, so I need at least 32k unique integers. uint8 only offers up to 255 while uint16 offers up to 65k. Uint32 is overkill and wastes memory for this project.

## 3. Transformer LM

### 3.1 Transformer LM Resource Accounting

Calculations are in [`cs336_basics/experiments/lm_size.ipynb`](cs336_basics/experiments/lm_size.ipynb).

**(a)**

| Component | Parameters | Count |
|---|---|---|
| Token embedding | vocab_size × d_model | once |
| **Per Transformer block:** | | × num_layers |
| ┣ RMSNorm (`ln1`) | d_model | |
| ┣ Multi-head self-attention (Q, K, V, O) | 4 × d_model² | |
| ┣ RMSNorm (`ln2`) | d_model | |
| ┗ SwiGLU (W₁, W₂, W₃) | 3 × d_model × d_ff | |
| Final RMSNorm (`ln_final`) | d_model | once |
| LM head | d_model × vocab_size | once |

Total = 2·vocab_size·d_model + num_layers·(4·d_model² + 2·d_model + 3·d_model·d_ff) + d_model

Plugging in vocab_size = 50,257, d_model = 1,600, d_ff = 4,288, and num_layers = 48, we get 1.64B parameters. At 4 bytes per parameter, that's about 6.56 GB.

**(b)**

First, the embedding is a lookup and has no matrix multiplies.

| Component | Matrix multiply | Count | FLOPs (all layers) |
|---|---|---|---|
| **Per Transformer block:** | | × num_layers | |
| ┣ Attention projections (Q, K, V, O) | (context_length × d_model) · (d_model × d_model) | 4 | 1.007 trillion |
| ┣ Attention scores (QKᵀ), summed over heads | (context_length × d_model) · (d_model × context_length) | 1 | 161.1 billion |
| ┣ Weighted sum (softmax · V), summed over heads | (context_length × context_length) · (context_length × d_model) | 1 | 161.1 billion |
| ┣ SwiGLU W₁, W₃ | (context_length × d_model) · (d_model × d_ff) | 2 | 1.342 trillion |
| ┗ SwiGLU W₂ | (context_length × d_ff) · (d_ff × d_model) | 1 | 671.1 billion |
| LM head | (context_length × d_model) · (d_model × vocab_size) | once | 164.7 billion |


This will require 3.5 Trillion flops. WOW. 

**(c)** 

| Component | FLOPs | % of total |
|---|---|---|
| **SwiGLU** | **2.013 trillion** | **57.4%** |
| ┣ W₁, W₃ | 1.342 trillion | 38.3% |
| ┗ W₂ | 671.1 billion | 19.1% |
| **Multi-head attention** | **1.329 trillion** | **37.9%** |
| ┣ Projections (Q, K, V, O) | 1.007 trillion | 28.7% |
| ┣ Scores (QKᵀ) | 161.1 billion | 4.6% |
| ┗ Weighted sum (softmax · V) | 161.1 billion | 4.6% |
| **LM head** | **164.7 billion** | **4.7%** |
| **Total** | **3.507 trillion** | **100%** |

**(d)** 

Share of total forward-pass FLOPs (context_length = 1,024):

| Component | Small (num_layers = 12, d_model = 768) | Medium (num_layers = 24, d_model = 1,024) | Large (num_layers = 36, d_model = 1,280) |
|---|---|---|---|
| Q, K, V, O projections | 19.9% | 24.9% | 27.2% |
| QKᵀ | 6.6% | 6.2% | 5.4% |
| softmax·V | 6.6% | 6.2% | 5.4% |
| SwiGLU W₁, W₃ | 26.5% | 33.2% | 36.3% |
| SwiGLU W₂ | 13.3% | 16.6% | 18.2% |
| LM head | 27.1% | 12.7% | 7.4% |
| **Total FLOPs** | **291.6B** | **827.0B** | **1.775T** |

As model size increases, the share of FLOPs spent on operations proportional to d_model², specifically the Q, K, V, O projections and SwiGLU, increases significantly. The LM head's share falls sharply because it scales only linearly with d_model. It has a large upfront cost from vocab_size, but as the model grows, it doesn't keep up with the rate at which d_model and num_layers increase. QKᵀ and softmax·V also shrink because of their linear dependence on d_model (instead of quadratic), but since they also scale with num_layers their percentage change is smaller than the head.

**(e)** 

Share of total forward-pass FLOPs for GPT-2 XL:

| Component | context_length = 1,024 | context_length = 16,384 |
|---|---|---|
| Q, K, V, O projections | 28.7% | 12.1% |
| QKᵀ | 4.6% | 30.9% |
| softmax·V | 4.6% | 30.9% |
| SwiGLU W₁, W₃ | 38.3% | 16.1% |
| SwiGLU W₂ | 19.1% | 8.0% |
| LM head | 4.7% | 2.0% |
| **Total FLOPs** | **3.507T** | **133.4T** |

Increasing GPT-2 XL's context length from 1,024 to 16,384 increases the total FLOPs from 3.5T to 133.4T. A disproportionate share of FLOPs goes to the matrix multiplications with a context_length² dependency, QKᵀ and softmax·V. The other operations are all linear in context_length, which made their FLOPs grow by about 16×.
## 4. Training a Transformer LM

### 4.2 The SGD Optimizer

**learning_rate_tuning**

Code is in [`cs336_basics/experiments/toy_sgd.ipynb`](cs336_basics/experiments/toy_sgd.ipynb).

![SGD loss across learning rates](images/sgd_lr_tuning.png)

The huge lr = 1,000 diverges, sending the loss toward infinity because the updates are way too big. lr = 10 decays steadily but slowly, so its loss doesn't improve as much as lr = 100, where the loss gets to about 1e-23 after 10 steps.
