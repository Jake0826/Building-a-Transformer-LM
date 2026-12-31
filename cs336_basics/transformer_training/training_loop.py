import argparse
import pathlib
import numpy as np 
import torch
from cs336_basics.modules import (Transformer, AdamW, 
cross_entropy_loss, get_batch, lr_cosine_schedule, gradient_clipping, save_checkpoint)

def training_loop(args):
    #checks 
    assert args.d_model % args.num_heads % 2 == 0
    #Print Parameter Count, estimated total flops 

    model = Transformer(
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
    optimizer = AdamW(
        params=model.parameters(),
        lr=args.max_learning_rate, 
        weight_decay=args.weight_decay,
        betas=args.betas,
        eps=args.eps_optimizer
    )

    #Learning Rate Housekeeping
    warmup_iters = int(args.train_iterations * 0.05)
    cosine_cycle_iters = args.train_iterations

    train_text = np.load(args.train_path, mmap_mode='r')
    valid_text = np.load(args.valid_path, mmap_mode='r')

    validation_iterations = set(np.linspace(0, args.train_iterations-1, num=100, dtype=np.int64))
    validation_count = 0

    for iteration in range(args.train_iterations):
        x_train, y_train = get_batch(train_text, args.batch_size, args.context_length, args.device)

        model.zero_grad()
        logits = model(x_train)
        
        lr = lr_cosine_schedule(iteration, args.max_learning_rate, args.min_learning_rate, warmup_iters, cosine_cycle_iters)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        loss = cross_entropy_loss(logits, y_train)
        loss.backward() 
        gradient_clipping(model.parameters(), args.max_l2_norm)
        optimizer.step() 
        print(f"TRAIN Iteration {iteration + 1}: {loss.item()}")

        if iteration in validation_iterations:
            model.eval()
            x_valid, y_valid = get_batch(valid_text, args.batch_size, args.context_length, args.device)
            with torch.no_grad():
                logits = model(x_valid)
            loss = cross_entropy_loss(logits, y_valid)
            print(f"VALIDATION Iteration {iteration + 1}: {loss.item()}")
            model.train()

            if validation_count % 10 == 0:
                save_checkpoint(model, optimizer, iteration, f"{args.out_path}/{args.run_name}_checkpoint_iteration_{iteration}.pt")
            validation_count += 1

    return model 


def get_args():
    parser = argparse.ArgumentParser()
    #General Parameters
    general = parser.add_argument_group('general')
    general.add_argument("--batch_size", default=32, type=int)
    general.add_argument("--context_length", default=1024, type=int)
    general.add_argument("--train_iterations", default=100, type=int)
    general.add_argument("--device", default='cpu', type=str)
    #general.add_argument("--dtype", default='float32', type=str)
    general.add_argument("--out_path", default='outputs/transformers/test', type=pathlib.Path)
    general.add_argument("--run_name", default='test1', type=str)

    #Train Paramters
    train = parser.add_argument_group('train')
    train.add_argument("--train_path", default='outputs/tokenizer/token_ids/TinyStoriesV2-GPT4-train-token-ids.npy', type=pathlib.Path)
    train.add_argument("--valid_path", default='outputs/tokenizer/token_ids/TinyStoriesV2-GPT4-valid-token-ids.npy', type=pathlib.Path)

    #Transformer Parameters
    transformer = parser.add_argument_group('transformer')
    transformer.add_argument("--vocab_size", default=10000, type=int)
    transformer.add_argument("--d_model", default=320, type=int)
    transformer.add_argument("--d_ff", default=900, type=int)
    transformer.add_argument("--num_layers", default=4, type=int)
    transformer.add_argument("--num_heads", default=4, type=int)
    transformer.add_argument("--eps_transformer", default=1e-5, type=float)
    transformer.add_argument("--rope_theta", default=10000, type=float)

    #Optimizer Parameters
    optimizer_params = parser.add_argument_group('optimizer_params')
    optimizer_params.add_argument("--weight_decay", default=1e-2, type=float)
    optimizer_params.add_argument("--betas", nargs=2, default=(0.9,0.95), type=float)
    optimizer_params.add_argument("--eps_optimizer", default=1e-8, type=float)

    #Learning Rate Parameters
    learning_rate = parser.add_argument_group('learning_rate')
    learning_rate.add_argument("--max_learning_rate", default=1e-3, type=float)
    learning_rate.add_argument("--min_learning_rate", default=1e-4, type=float)
    # learning_rate.add_argument("--warmup_iters", type=int)
    # learning_rate.add_argument("--cosine_cycle_iters", type=int)     

    #Gradient Clipping
    max_l2_norm = parser.add_argument_group('max_l2_norm')
    max_l2_norm.add_argument("--max_l2_norm", default=1.0, type=float)

    return parser.parse_args()

if __name__ == "__main__":
    args = get_args()
    training_loop(args)


