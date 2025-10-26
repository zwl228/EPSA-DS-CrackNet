### 1.Training
sh ./scripts/train_deepcrack.sh <gpu_id>

### 2.Testing
sh ./scripts/test_deepcrack.sh <gpu_id>

### 3.Evaluation
cd eval
python eval.py --metric_mode prf --model_name deepcrack --output deepcrack.prf
