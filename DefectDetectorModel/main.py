from ultralytics import YOLO
from roboflow import Roboflow
from dotenv import load_dotenv
import os
import wandb

load_dotenv()

# Retrieve Keys
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
WANDB_API_KEY = os.getenv("WANDB_API_KEY")

# Roboflow Project Details
RF_WORKSPACE = "yolox-qcftu"
RF_PROJECT = "pcb-defect-y2wuo"
RF_VERSION = 11

# Model selection
MODEL_NAME = 'yolo26s.pt' 

# Training parameters
EPOCHS = 100
IMG_SIZE = 640
BATCH_SIZE = -1
EXPORT_NAME = 'pcb_defect_yolo26.onnx'

def setup_wandb():
	"""Initializes Weights & Biases if the key is present."""
	if not WANDB_API_KEY:
		print("WANDB_API_KEY not found in .env. Training will proceed without remote logging.")
		return

	print("Logging into Weights & Biases...")
	try:
		wandb.login(key=WANDB_API_KEY)
		print("WandB login successful.")
	except Exception as e:
		print(f"WandB login failed: {e}")

def download_dataset():
	"""Downloads the dataset from Roboflow in YOLOv8 format."""
	print("Connecting to Roboflow...")
	
	if not ROBOFLOW_API_KEY:
		print("Error: ROBOFLOW_API_KEY not found in .env file.")
		return None

	try:
		rf = Roboflow(api_key=ROBOFLOW_API_KEY)
		project = rf.workspace(RF_WORKSPACE).project(RF_PROJECT)
		version = project.version(RF_VERSION)
		dataset = version.download("yolov8")
		
		yaml_path = os.path.join(dataset.location, 'data.yaml')
		print(f"Dataset downloaded to: {yaml_path}")
		return yaml_path

	except Exception as e:
		print(f"Roboflow download failed: {e}")
		return None

def train_and_export(dataset_yaml):
	print(f"Loading {MODEL_NAME} (Ultralytics YOLO26)...")
	model = YOLO(MODEL_NAME)

	print(f"Starting training on RTX 3090 Ti with Auto-Batch...")
	try:
		# project argument groups runs in WandB under this name
		results = model.train(
			data=dataset_yaml,
			epochs=EPOCHS,
			imgsz=IMG_SIZE,
			batch=BATCH_SIZE,
			patience=15,
			name='pcb_yolo26',
			project='pcb-defect-detection', 
			device=0,
		)
	except Exception as e:
		print(f"Training failed: {e}")
		return

	# Validation
	print("Validating model...")
	metrics = model.val()
	
	print("\n--- Validation Results ---")
	print(f"Mean Precision (mp): {metrics.box.mp:.4f}")
	print(f"Mean Recall (mr):	{metrics.box.mr:.4f}")
	print(f"mAP@50:			  {metrics.box.map50:.4f}")
	print(f"mAP@75:			  {metrics.box.map75:.4f}")
	print(f"mAP@50-95:		   {metrics.box.map:.4f}")
	print("--------------------------\n")

	# Export to ONNX
	print("Exporting to ONNX...")
	export_path = model.export(format='onnx', opset=12, dynamic=False, simplify=True)
	
	print(f"Export complete: {export_path}")
	print("NOTE: YOLO26 is NMS-Free. You no longer need to decode bounding boxes manually in C#!")
	
	# Finish the WandB run if it was started
	if wandb.run:
		wandb.finish()

if __name__ == '__main__':
	setup_wandb()
	yaml_path = download_dataset()
	
	if yaml_path and os.path.exists(yaml_path):
		train_and_export(yaml_path)
	else:
		print("Could not find data.yaml. Exiting.")
