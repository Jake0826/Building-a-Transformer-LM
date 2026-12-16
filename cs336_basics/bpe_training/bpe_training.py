import os
from typing import BinaryIO
import collections 
import regex as re
from multiprocessing import Pool
import logging
from datetime import datetime 
import heapq 
import resource 
import pickle 

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class MaxHeapObj:
    __slots__ = ['val']
    def __init__(self, val): self.val = val
    def __lt__(self, other): return self.val > other.val
    def __eq__(self, other): return self.val == other.val 
    def __repr__(self): return str(self.val)

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

def _pretokenize(start, end, input_path, special_tokens):
    pretokenizer_i = collections.Counter()
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        # Run pre-tokenization on your chunk and store the counts for each pre-token
        if special_tokens:
            pattern = "|".join([re.escape(special_token) for special_token in special_tokens])
            segments = re.split(pattern, chunk)
        else:
            segments = [chunk]

        for segment in segments:
            for m in re.finditer(PAT, segment):
                pretokenizer_i[m.group()] += 1
        
    pretokenizer_bytes = {}
    for k, v in pretokenizer_i.items():
        pretokenizer_bytes[tuple(bytes([i]) for i in k.encode("utf-8"))]  = v
    return pretokenizer_bytes

def _merge_pair(tple, b1, b2):
    new_tple = []
    idx = 0
    while idx < len(tple):
        if idx < len(tple) - 1 and tple[idx] == b1 and tple[idx + 1] == b2:
            new_tple.append(b1 + b2)
            idx += 2
        else:
            new_tple.append(tple[idx])
            idx += 1
    return tuple(new_tple)

def _update_pair_counts(freq, tple, count):
    for b1, b2 in zip(tple[:-1], tple[1:]):
        freq[(b1, b2)] += count
        if freq[(b1, b2)] == 0:
            del freq[(b1, b2)]
    return freq

def _run_train_bpe_naive(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str] = ["<|endoftext|>"],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    start_time = datetime.now()
    num_processes = kwargs.get('num_processes', 1)

    VOCAB = {i : bytes([i]) for i in range(256)} 
    for idx, token in enumerate(special_tokens):
        VOCAB[256 + idx] = token.encode('UTF-8')
    TOTAL_MERGES = vocab_size - len(VOCAB)

    pretokenizer = collections.Counter()
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    if num_processes == 1:
        start, end = boundaries[0], boundaries[-1]
        pretokenizer = _pretokenize(start, end, input_path, special_tokens)
    else:
        with Pool(num_processes) as p:
            pretokenizers = p.starmap(
                _pretokenize, [(start, end, input_path, special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])]
            )
        for pretokenizer_i in pretokenizers:
            pretokenizer.update(pretokenizer_i)

    end_pretoken_time = datetime.now()
    print(f'Pre Tokenization Finished in {end_pretoken_time - start_time}')
    # Tokenize
    tokenizer = pretokenizer.copy()
    num_merges = 0
    MERGES = []

    freq = collections.defaultdict(int)
    for tple, count in tokenizer.items():
        freq = _update_pair_counts(freq, tple, count)

    while num_merges < TOTAL_MERGES:
        if num_merges % 1000 == 0:
            print(f'{datetime.now()} num_merges: {num_merges}\n')
        top_pair = max(freq, key = lambda key : (freq[key], key))
        MERGES.append((top_pair[0], top_pair[1]))
        top_pair_merged = top_pair[0] + top_pair[1]
        VOCAB[len(VOCAB)] = top_pair_merged

        for tple, count in list(tokenizer.items()):
            if top_pair[0] in tple and top_pair[1] in tple:
                new_tple = _merge_pair(tple, top_pair[0], top_pair[1])
                if tple != new_tple:
                    tokenizer[new_tple] = count
                    del tokenizer[tple]

                    freq = _update_pair_counts(freq, tple, count*-1)
                    freq = _update_pair_counts(freq, new_tple, count)

        num_merges += 1
    print(f'Tokenization Finished in {end_pretoken_time - datetime.now()}')
    return VOCAB, MERGES

def _update_pair_counts_heap(pair_counts, new_tple, old_tple, count):
    updated_pairs = set()
    for pair in zip(new_tple[:-1], new_tple[1:]):
        pair_counts[pair] += count
        updated_pairs.add(pair)
    for pair in zip(old_tple[:-1], old_tple[1:]):
        pair_counts[pair] -= count
        updated_pairs.add(pair)

    return updated_pairs

def _run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str] = ["<|endoftext|>"],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    start_time = datetime.now()
    num_processes = kwargs.get('num_processes', 1)

    VOCAB = {i : bytes([i]) for i in range(256)} 
    for idx, token in enumerate(special_tokens):
        VOCAB[256 + idx] = token.encode('UTF-8')
    TOTAL_MERGES = vocab_size - len(VOCAB)

    pretokenizer = collections.Counter()
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    if num_processes == 1:
        start, end = boundaries[0], boundaries[-1]
        pretokenizer = _pretokenize(start, end, input_path, special_tokens)
    else:
        with Pool(num_processes) as p:
            pretokenizers = p.starmap(
                _pretokenize, [(start, end, input_path, special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])]
            )
        for pretokenizer_i in pretokenizers:
            pretokenizer.update(pretokenizer_i)

    end_pretoken_time = datetime.now()
    print(f'Pre Tokenization Finished in {end_pretoken_time - start_time}\n')
    print(f'Pre Tokenizer Items: {len(pretokenizer)}')
    print(f'Pre Tokenizer Total Words: {sum(pretokenizer.values())}')

    with open(f'outputs/bpe_training/owl_training_pretokenizer.pkl', 'wb') as f:
        pickle.dump(pretokenizer, f)

    # Tokenize
    num_merges = 0
    MERGES = []

    words = []
    pair_to_words = collections.defaultdict(set)
    pair_counts = collections.defaultdict(int)
    for idx, (tple, count) in enumerate(pretokenizer.items()):
        words.append((tple, count))
        for b1, b2 in zip(tple[:-1], tple[1:]):
            pair_counts[(b1, b2)] += count
            pair_to_words[(b1, b2)].add(idx)

    del pretokenizer
    heap = [MaxHeapObj((value, key)) for key, value in pair_counts.items()]
    heapq.heapify(heap)
    updates = 0

    while num_merges < TOTAL_MERGES:
        if num_merges % 100 == 0:
            print(f"""
{datetime.now()} num_merges: {num_merges} len(heap): {len(heap)} resource.getrusage GB: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024 / 1024}
            """)
        top_pair_freq, top_pair = heapq.heappop(heap).val
        while top_pair not in pair_counts or top_pair_freq != pair_counts[top_pair]:
            top_pair_freq, top_pair = heapq.heappop(heap).val
        MERGES.append(top_pair)
        VOCAB[len(VOCAB)] = top_pair[0] + top_pair[1]
        updated_pairs = set()

        for idx in pair_to_words[top_pair]:
            old_tple, count = words[idx]
            new_tple = _merge_pair(old_tple, top_pair[0], top_pair[1])
            if new_tple != old_tple:
                updates +=1
                for b1, b2 in zip(new_tple[:-1], new_tple[1:]):
                    pair_to_words[(b1, b2)].add(idx)
                words[idx] = (new_tple, count)
                updated_pairs |= _update_pair_counts_heap(pair_counts, new_tple, old_tple, count)   
                         
        for pair in updated_pairs:
            if pair_counts[pair] != 0:
                heapq.heappush(heap, MaxHeapObj((pair_counts[pair], pair)))
            else:
                del pair_counts[pair]
        
        del pair_to_words[top_pair]
        num_merges += 1
    print(f'Tokenization Finished in {datetime.now() - end_pretoken_time}')
    print(f'updates {updates}')
    return VOCAB, MERGES

