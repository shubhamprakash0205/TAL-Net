from model import TemporalBoundaryModel
from dataset import ActivityNetTALDataset
from torch.utils.data import DataLoader 
from pathlib import Path
import torch

PARENT_DIR = Path.cwd() / ".."
ANNOTATIONS_FILE = "files/data/activitynet_1.3_annotations.json"
FEATURES_FOLDER = "files/data/fix_feat_100"
OUTPUT_DIR = "files/results"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

dataset = ActivityNetTALDataset(
	annotation_file = PARENT_DIR / ANNOTATIONS_FILE,
	feature_dir = PARENT_DIR / FEATURES_FOLDER ,
	subset="training"
	)

xdataloader = DataLoader(dataset,batch_size=1)
model = TemporalBoundaryModel()

checkpoint = torch.load(PARENT_DIR / OUTPUT_DIR / 'last.pth', map_location = device)
model.load_state_dict(checkpoint['model_state_dict'])


for batch in xdataloader:
	features = batch['features']
	prediction = model(features)
	#print('TYPE:',model.named_parameters())
	count = 0
	for name,value in model.named_parameters():
		#print('NAME:',name,' MINIMUM:',value.grad().min(),' MAXIMUM:',value.grad().max(),' MEAN:',value.grad().mean())
		#print('VALUE',value)
		print(name)
		count += 1
		#break 
	print(count)
	break

import argparse
def parse_args():
	parser = argparse.ArgumentParser(
		description="Train the 100-position ActivityNet TAL model"
		)

	parser.add_argument("--pinmemory", action="store_true")
	parser.add_argument("--epochs", type=int, default=50)
	
	
args = parse_args()	
print(args.epochs,type(args.epochs))
	





