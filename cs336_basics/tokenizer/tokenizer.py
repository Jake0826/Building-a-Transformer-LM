from cs336_basics.bpe_training.bpe_training import PAT
from typing import Iterable, Iterator
import collections
import regex as re
import pickle
import json

class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None):
        self.vocab = vocab 
        self.inverse_vocab = {v : k for k,v in vocab.items()}
        self.merges = merges
        self.special_tokens = special_tokens
        if self.special_tokens:
            self.special_tokens.sort(key=len, reverse=True)


    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        with open(vocab_filepath, 'rb') as f:
            vocab = pickle.load(f)
            # if vocab_filepath.endswith('.pkl'):
            #     vocab = pickle.load(f)
            # elif vocab_filepath.endswith('.json'):
            #     vocab = json.load(f)
            #     vocab = {v: k.encode('UTF-8') for k,v in vocab.items()}
            # else:
            #     raise NotImplementedError("Vocab file must be .json or .pkl format")
            
        with open(merges_filepath, 'rb') as f:
            merges = pickle.load(f)
            # if merges_filepath.endswith('.pkl'):
            #     merges = pickle.load(f)
            # elif merges_filepath.endswith('.txt'):
            #     merges = []
            #     with open("/Users/jakesilver/Documents/cs336/assignment1-basics/tests/fixtures/gpt2_merges.txt", "r") as fp:
            #         for line in fp:
            #             b1, b2 = line.split()
            #             merges.append((b1.encode('UTF-8'), b2.encode('UTF-8')))
            # else:
            #     raise NotImplementedError("Merges file must be in .txt or .json format")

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
            word = tokens[j]
            if self.special_tokens and word in self.special_tokens:
                encoded.append(self.inverse_vocab[word.encode('UTF-8')])
            else:
                for merge in self.merges:
                    i = 0
                    while i < len(word) - 1:
                        if (word[i], word[i+1]) == merge:
                            word[i] = word[i] + word[i+1]
                            word.pop(i+1)
                        else:
                            i += 1
                for item in word:
                    encoded.append(self.inverse_vocab[item])
        return encoded

    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for line in iterable:
            yield from self.encode(line)
    
    def decode(self, indices: list[int]) -> str:
        bytes = [self.vocab[i] for i in indices]
        return b"".join(bytes).decode('UTF-8', errors='replace')