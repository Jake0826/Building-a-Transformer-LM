from cs336_basics.bpe_training.bpe_training import PAT
from typing import Iterable, Iterator
import collections
import regex as re
import pickle
import json
import heapq

class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None):
        self.vocab = vocab 
        self.inverse_vocab = {v : k for k,v in vocab.items()}

        self.merges = merges
        self.merges_rank = {}
        for rank, merge in enumerate(self.merges):
            self.merges_rank[merge] = rank
        self.global_merges_cache = {}

        self.special_tokens = special_tokens
        if self.special_tokens:
            self.special_tokens = sorted(self.special_tokens, key=len, reverse=True)


    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        with open(vocab_filepath, 'rb') as f:
            vocab = pickle.load(f)
        with open(merges_filepath, 'rb') as f:
            merges = pickle.load(f)
        return Tokenizer(vocab, merges, special_tokens)

    def encode(self, string: str) -> list[int]:
        tokens = [] 
        if self.special_tokens:
            pattern = '(' +  "|".join([re.escape(special_token) for special_token in self.special_tokens]) + ')' 
            segments = re.split(pattern, string)
        else:
            segments = [string]

        for segment in segments:
            if self.special_tokens and segment in self.special_tokens:
                    tokens.append(segment)
            else:
                for m in re.finditer(PAT, segment):
                    tokens.append(list(bytes([i]) for i in m.group().encode("UTF-8")))

        encoded = []
        for j in range(len(tokens)):
            if self.special_tokens and tokens[j] in self.special_tokens:
                encoded.append(self.inverse_vocab[tokens[j].encode('UTF-8')])
            elif tuple(tokens[j]) in self.global_merges_cache:
                for token in self.global_merges_cache[tuple(tokens[j])]:
                    encoded.append(token)
            else:   
                word = tokens[j].copy()
                merge_cache = []
                for b1, b2 in zip(word[:-1], word[1:]):
                    if (b1, b2) in self.merges_rank:
                        merge_cache.append((self.merges_rank[(b1, b2)], (b1, b2)))
                
                while len(merge_cache) > 0:
                    to_merge = min(merge_cache)
                    merge_cache.remove(to_merge)
                    (_, (b1, b2)) = to_merge 
            
                    i = 0
                    while i < len(word) - 1:
                        if (word[i], word[i+1]) == (b1, b2):
                            word[i] = word[i] + word[i+1]
                            word.pop(i+1)

                            # Update Behind
                            if i > 0:
                                to_remove = (word[i-1], b1)
                                to_add = word[i-1], word[i]

                                if to_remove in self.merges_rank and (self.merges_rank[to_remove], to_remove) in merge_cache:
                                    merge_cache.remove((self.merges_rank[to_remove], to_remove))
                                if to_add in self.merges_rank:
                                    merge_cache.append((self.merges_rank[to_add], to_add))

                            #Update Ahead
                            if i < len(word) - 1:
                                to_remove = (b2, word[i+1])
                                to_add = word[i], word[i+1]

                                if to_remove in self.merges_rank and (self.merges_rank[to_remove], to_remove) in merge_cache:
                                    merge_cache.remove((self.merges_rank[to_remove], to_remove))
                                if to_add in self.merges_rank:
                                    merge_cache.append((self.merges_rank[to_add], to_add))
                            break
                        else:
                            i += 1

                if len(tokens[j]) > 1:
                    self.global_merges_cache[tuple(tokens[j])] = [self.inverse_vocab[token] for token in word]
                for token in word:
                    encoded.append(self.inverse_vocab[token])
        return encoded

    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for i in iterable:
            yield from self.encode(i)
    
    def decode(self, indices: list[int]) -> str:
        bytes = [self.vocab[i] for i in indices]
        return b"".join(bytes).decode('UTF-8', errors='replace')