from cs336_basics.bpe_training.bpe_training import _run_train_bpe
from cs336_basics.tokenizer.tokenizer import Tokenizer
import pickle
from pathlib import Path
from datetime import datetime 
import numpy as np 

def bpe_experiments(
        DATA_PATH='data/TinyStoriesV2-GPT4-train.txt', 
        dataset = 'TinyStoriesV2-GPT4',
        VOCAB_SIZE=10000, 
        num_processes=4
        ):
    
    start = datetime.now()
    SPECIAL_TOKENS = ["<|endoftext|>"]

    vocab, merges = _run_train_bpe(DATA_PATH, VOCAB_SIZE, SPECIAL_TOKENS, num_processes=num_processes)


    with open(f'outputs/bpe_training/{dataset}_vocab.pkl', 'wb') as f:
        pickle.dump(vocab, f)

    with open(f'outputs/bpe_training/{dataset}_merges.pkl', 'wb') as f:
        pickle.dump(merges, f)
    
    end = datetime.now()
    print(f'Wallclock Time: {end-start}')
    return



def tokenizer_experiments():
    Path.mkdir(Path('outputs/tokenizer'), parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_files(
        #vocab_filepath='outputs/bpe_training/tinystories/TinyStoriesV2-GPT4_vocab.pkl',
        #merges_filepath='outputs/bpe_training/tinystories/TinyStoriesV2-GPT4_merges.pkl',
        vocab_filepath='outputs/bpe_training/owt_train/owt_train_vocab.pkl',
        merges_filepath='outputs/bpe_training/owt_train/owt_train_merges.pkl',
        special_tokens=["<|endoftext|>"]        
    )

    #filepath = 'data/TinyStoriesV2-GPT4-train.txt'
    filepath = 'data/owt_train.txt'
    # with open(filepath) as infile:
    #     lines=0
    #     words=0
    #     characters=0
    #     for line in infile:
    #         wordslist=line.split()
    #         lines=lines+1
    #         words=words+len(wordslist)
    #         characters += sum(len(word) for word in wordslist)
    # print(lines)
    # print(words)
    # print(characters)

    def _generator(f, print_freq):
        count = 0
        last = datetime.now()
        for token in tokenizer.encode_iterable(f):
            yield token 

            count += 1
            if count % print_freq == 0:
                elapsed = datetime.now() - last 
                last = datetime.now()
                print(f"Line {count}: {elapsed}")

    start = datetime.now()
    with open(filepath, 'r') as f:
        token_ids = np.fromiter(_generator(f, 100_000_000), np.uint16)

    end = datetime.now() 
    print(f"Total Time {end - start}")


    np.save(f'outputs/tokenizer/owt_train-token-ids.npy', token_ids)
    
    return 
if __name__ == "__main__": 
    # BPE Training
    #bpe_experiments(f'data/owt_train.txt', 'owt_train', 32000, 4)
    #bpe_experiments(f'data/TinyStoriesV2-GPT4-train.txt', 'TinyStoriesV2-GPT4', 10000, 4)

    #Tokenizer 
    tokenizer_experiments()


