import argparse
import pathlib
import numpy as np 
import torch
import wandb
import datetime
from collections.abc import Callable
from cs336_basics.modules import (Transformer, AdamW, 
cross_entropy_loss, get_batch, lr_cosine_schedule, gradient_clipping, save_checkpoint, load_checkpoint,
calculate_flops, calculate_model_parameters, millify, seed_everything)
from cs336_basics.modules import generate 
from cs336_basics.tokenizer import Tokenizer
from pathlib import Path
import numpy.typing as npt

def evaluate_model(model: Transformer, tokenizer: Tokenizer, criterion: Callable, optimizer: AdamW, iteration: int, evaluation_dataset: npt.NDArray, checkpoint_path: str | None, args):
    model.eval()
    x_valid, y_valid = get_batch(evaluation_dataset, args.batch_size, args.context_length, args.device)
    with torch.no_grad():
        logits = model(x_valid)
    loss = criterion(logits, y_valid)
    run.log({"valid/loss": loss.item()}, step=iteration)

    sample_token_ids = tokenizer.encode(args.sample_string)
    sample_token_ids_tensor = torch.tensor(sample_token_ids, device=args.device, dtype=torch.int64).reshape(1,-1)
    predicted_tokens = generate(model, sample_token_ids_tensor, args.context_length, args.max_new_tokens, tokenizer.encode("<|endoftext|>")[0], args.temperature, args.top_p)
    output_text = tokenizer.decode(predicted_tokens.flatten().tolist())

    run.log({"output_text": output_text}, step=iteration)
    model.train()
    if checkpoint_path is not None:
        save_checkpoint(model, optimizer, iteration, checkpoint_path)

def build_model(args) -> Transformer:
    return Transformer(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        eps=args.eps_transformer,
        rope_theta=args.rope_theta,
        device=args.device,
        dtype=torch.float32
    )

def build_optimizer(model, args) -> AdamW:
    return AdamW(
        params=model.parameters(),
        lr=args.max_learning_rate, 
        weight_decay=args.weight_decay,
        betas=args.betas,
        eps=args.eps_optimizer
    )

def build_tokenizer(args) -> Tokenizer:
    return Tokenizer.from_files(
        vocab_filepath=args.vocab_filepath, 
        merges_filepath=args.merges_filepath, 
        special_tokens=args.special_tokens
    )

def training_loop(run, args):
    Path(args.out_path).mkdir(parents=True, exist_ok=True)

    model = build_model(args)
    optimizer = build_optimizer(model, args)
    tokenizer = build_tokenizer(args)
    criterion = cross_entropy_loss

    wandb.log({'num_params': sum(p.numel() for p in model.parameters())})
    if args.resume_path is not None:
        args.iteration = load_checkpoint(args.resume_path, model, optimizer)

    wandb.watch(model, criterion, log="all", log_freq=10)


    validation_iterations = set(np.linspace(0, args.train_iterations-1, num=args.eval_interval, dtype=np.int64))
    checkpoint_iterations = set(np.linspace(0, args.train_iterations-1, num=args.eval_interval, dtype=np.int64))

    train_text = np.load(args.train_path, mmap_mode='r')
    evaluation_text = np.load(args.valid_path, mmap_mode='r')
    for iteration in range(args.train_iterations):
        start_time = datetime.datetime.now()
        x_train, y_train = get_batch(train_text, args.batch_size, args.context_length, args.device)

        model.zero_grad()
        logits = model(x_train)
        
        lr = lr_cosine_schedule(iteration, args.max_learning_rate, args.min_learning_rate, args.train_iterations * args.warmup_iters_frac, args.train_iterations)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        loss = cross_entropy_loss(logits, y_train)
        loss.backward() 
        gradient_clipping(model.parameters(), args.max_l2_norm)
        optimizer.step() 
        run.log({"train/loss": loss.item(), 
                 'train/time': str(datetime.datetime.now() - start_time), 
                 'train/num_tokens': torch.numel(x_train)},
                 step=iteration
                 )
          
        if iteration in validation_iterations:
            checkpoint_path = None
            if iteration in checkpoint_iterations:
                checkpoint_path = f"{args.out_path}/{run.name}_checkpoint_iteration_{iteration}.pt"
            evaluate_model(model, tokenizer, criterion, optimizer, iteration, evaluation_text, checkpoint_path, args)

    return model 
        
        
def get_args():
    parser = argparse.ArgumentParser()

    data_args = parser.add_argument_group('data')
    data_args.add_argument("--train_path", default='outputs/tokenizer/token_ids/TinyStoriesV2-GPT4-train-token-ids.npy', type=pathlib.Path)
    data_args.add_argument("--valid_path", default='outputs/tokenizer/token_ids/TinyStoriesV2-GPT4-valid-token-ids.npy', type=pathlib.Path)

    tokenizer_args = parser.add_argument_group('tokenizer')
    tokenizer_args.add_argument("--vocab_filepath", default='outputs/bpe_training/tinystories/TinyStoriesV2-GPT4_vocab.pkl', type=pathlib.Path)
    tokenizer_args.add_argument("--merges_filepath", default='outputs/bpe_training/tinystories/TinyStoriesV2-GPT4_merges.pkl', type=pathlib.Path)
    tokenizer_args.add_argument("--special_tokens", default=["<|endoftext|>"], nargs="+", type=str)

    model_args = parser.add_argument_group('model_args')
    model_args.add_argument("--vocab_size", default=10000, type=int)
    model_args.add_argument("--context_length", default=256, type=int)
    model_args.add_argument("--d_model", default=512, type=int)
    model_args.add_argument("--d_ff", default=1344, type=int)
    model_args.add_argument("--num_layers", default=4, type=int)
    model_args.add_argument("--num_heads", default=16, type=int)
    model_args.add_argument("--eps_transformer", default=1e-5, type=float)
    model_args.add_argument("--rope_theta", default=10000, type=float)

    optimizer_params = parser.add_argument_group('optimizer_params')
    optimizer_params.add_argument("--weight_decay", default=1e-2, type=float)
    optimizer_params.add_argument("--betas", nargs=2, default=(0.9,0.95), type=float)
    optimizer_params.add_argument("--eps_optimizer", default=1e-8, type=float)
    optimizer_params.add_argument("--max_l2_norm", default=1.0, type=float)

    learning_rate_args = parser.add_argument_group('learning_rate')
    learning_rate_args.add_argument("--max_learning_rate", default=1e-3, type=float)
    learning_rate_args.add_argument("--min_learning_rate", default=1e-4, type=float)
    learning_rate_args.add_argument("--warmup_iters_frac", default=0.05, type=float)

    training_args = parser.add_argument_group('training')
    training_args.add_argument("--batch_size", default=32, type=int)
    training_args.add_argument("--train_iterations", default=5000, type=int)
    training_args.add_argument("--device", default='mps', type=str)
    training_args.add_argument("--seed", default=42, type=int)

    evaluation_args = parser.add_argument_group('evaluation')
    evaluation_args.add_argument("--eval_interval", default=100, type=int)
    evaluation_args.add_argument("--checkpoint_interval", default=100, type=int)

    sampling_params = parser.add_argument_group('sampling')
    sampling_params.add_argument("--sample_string", default='Once upon a time', type=str)
    sampling_params.add_argument("--temperature", default=1.0, type=float)
    sampling_params.add_argument("--top_p", default=1.0, type=float)
    sampling_params.add_argument("--max_new_tokens", default=256, type=int)

    logging_params = parser.add_argument_group('logging')
    logging_params.add_argument("--project", default='cs336-a1-tinystories', type=str)
    logging_params.add_argument("--run_name", default=None, type=str)
    logging_params.add_argument("--wandb_mode", default='online', type=str)

    checkpointing_params = parser.add_argument_group('checkpointing')
    checkpointing_params.add_argument("--out_path", default='outputs/transformers/test', type=pathlib.Path)
    checkpointing_params.add_argument("--resume_path", default=None, type=pathlib.Path)

    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()
    seed_everything(args.seed)
    with wandb.init(project=args.project, name=args.run_name, config=vars(args), mode=args.wandb_mode) as run:
        training_loop(run, args)


