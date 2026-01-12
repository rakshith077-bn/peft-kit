# Fine-Tuning Vision with Transformer for Image Classification

The current update supports Lion-Optimizer.


## Getting Started
- Creates dependency issues with python3.11 version and above. Create venv with **python3.10** using ```python3.10 -m venv venv```

- Run
```bash
chmod +x peft.sh
./peft.sh
```
### Note
- To enable GPU training within macOS environment, install ```tensorFlow-macos``` & ```tensorFlow-metal```.

## Usage
```
cd src 
```

```python
python3 finetune.py --help 
python3 feature_extraction.py --help 
```

- run finetune.py witt:
```python
python3 finetune.py --data-path sample_data --num-epochs <num-epochs> --batch-size <batch-size>
```

- Extract features with
```python
python3 feature_extraction.py --model_path <.pth path> --dataset_path <dataset_path>
```

### Dataset Format: 
The dataset is expected to be in the following format:

```python
sample_data
├── folder 
    ├── class1
    ├── class2
    └── ...
```

### Output
- Outputs `.pth` file within the same directory. 

If you identify an error, a possible fix or improvement, open a clearly defined pull request.

## License
This project is open source and available under the [MIT License](LICENSE).
