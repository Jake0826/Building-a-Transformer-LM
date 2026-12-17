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

**(c)** Using the OWT vocab and merges, my tokenizer encodes 10M tokens (10M tokens × 4.42 bytes/token ≈ 44.2 MB) about every 15.6 seconds, a throughput of about 2.83 MB/s, so linearly extrapolating to the 825 GB Pile would take 825,000 MB ÷ 2.83 MB/s ≈ 80 hours. This could be cut roughly 4x, to about 20 hours, by parallelizing across 4 cores, which I have not yet implemented. The OWT Train dataset finished in just over an hour. 

**(d)** All token ids are nonnegative, so I should use uint instead of int, which takes the same space but doubles the positive range. I have 32k unique token ids, so I need at least 32k unique integers. uint8 only offers up to 255 while uint16 offers up to 65k. Uint32 is overkill and wastes memory for this project.