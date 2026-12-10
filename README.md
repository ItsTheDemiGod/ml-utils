# ml-utils

Small dependency-light helpers for the parts of ML data prep that are
easy to get subtly wrong. Standard library only; numpy and torch are
used when they are installed and skipped when they are not.

## Install

Copy the `mlutils/` folder into your project. There is nothing to pip install.

## mlutils.splits

```python
from mlutils.splits import split_three, class_balance

train, val, test = split_three(labels, ratios=(0.7, 0.15, 0.15), seed=0)
print(class_balance(labels, test))
```

Each class is shuffled and cut separately, so a rare class cannot fall
out of a split entirely the way it can with a single global cut. Every
class with at least three examples appears in all three sets. Rounding
remainders fall through to the test set.

## mlutils.seeding

```python
from mlutils.seeding import seed_everything, worker_init_fn

print(seed_everything(42))
# {'random': True, 'numpy': True, 'torch': True}

loader = DataLoader(ds, num_workers=4, worker_init_fn=worker_init_fn)
```

`seed_everything` returns which libraries it actually seeded, so a
training script can log that instead of assuming. Pass `worker_init_fn`
to a DataLoader as well: workers are forked after seeding and otherwise
share one RNG stream.

## Notes

`cudnn.deterministic` covers GPU kernels only, never the data pipeline.
If runs still differ, the augmentation RNG is usually the culprit.
