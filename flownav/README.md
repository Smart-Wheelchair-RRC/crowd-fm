# FlowNav

#

## Basic Usage

Install Dependencies with 
```
pip install -r requirements.txt
pip install -e .
```

Change directory
```
cd flownav
```

Flow Model is accelerated using torch.compile(). Make sure there is an active C compiler in your conda environment. If not use:
```
conda install -c conda-forge gcc gxx
```

Run the train loop with
```
python -m flownav.tools.train
```

Add the following flags to change max epochs and batch size:
```
python -m flownav.tools.train --batch_size 32 --max_epochs 300
```

The inference loop can be run as follows, with the results being saved to results/inference.png:
```
python -m flownav.tools.infer
```

### WandB logging

By default, wandb logging is turned on, so if you wish to use your wandb account, please make a .env file, with your wandb api key as follows:
```
WANDB_API_KEY=<YOUR-API-KEY>
WANDB_PROJECT=flowbarn_minimal
```
