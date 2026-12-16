from cs336_basics.bpe_training.bpe_training import _run_train_bpe
import pickle
from pathlib import Path
from datetime import datetime 

def tokenizer_experiments(
        DATA_PATH='data/TinyStoriesV2-GPT4-train.txt', 
        dataset = 'TinyStoriesV2-GPT4',
        VOCAB_SIZE=10000, 
        num_processes=4
        ):
    
    start = datetime.now()
    Path.mkdir(Path('outputs/tokenizer'), parents=True, exist_ok=True)
    SPECIAL_TOKENS = ["<|endoftext|>"]

    vocab, merges = _run_train_bpe(DATA_PATH, VOCAB_SIZE, SPECIAL_TOKENS, num_processes=num_processes)


    with open(f'outputs/bpe_training/{dataset}_vocab.pkl', 'wb') as f:
        pickle.dump(vocab, f)

    with open(f'outputs/bpe_training/{dataset}_merges.pkl', 'wb') as f:
        pickle.dump(merges, f)
    
    end = datetime.now()
    print(f'Wallclock Time: {end-start}')
    return



if __name__ == "__main__": 
    tokenizer_experiments(f'data/owt_train.txt', 'owt_train', 32000, 4)
    #tokenizer_experiments(f'data/TinyStoriesV2-GPT4-train.txt', 'TinyStoriesV2-GPT4', 10000, 4)
