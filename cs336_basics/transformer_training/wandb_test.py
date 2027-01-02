import wandb

# Project that the run is recorded to
project = "my-awesome-project"

with wandb.init(project=project) as run:
   run.log({"accuracy": 0.9, "loss": 0.1})