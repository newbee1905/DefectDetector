using System;
using System.Collections.Generic;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

public class DetectionResult {
	public string Label { get; set; } = "Unknown";
	public float Confidence { get; set; }
	public bool IsDefect { get; set; }
	public Rect Box { get; set; }
}

public class InferenceEngine : IDisposable {
	private readonly InferenceSession _session;
	private readonly string _inputName;

	private readonly string[] _classes = new[] { 
		"missing_hole", 
		"mouse_bite", 
		"open_circuit", 
		"short", 
		"spur", 
		"spurious_copper" 
	};

	// Standard YOLO Input Size
	private const int InputWidth = 640;
	private const int InputHeight = 640;

	public InferenceEngine(string modelPath) {
		var options = new SessionOptions();
		// options.AppendExecutionProvider_CUDA(); 

		try {
			 _session = new InferenceSession(modelPath, options);
		} catch (Exception ex) {
			throw new Exception($"Failed to load ONNX model. Ensure '{modelPath}' exists. Details: {ex.Message}");
		}

		_inputName = _session.InputMetadata.Keys.First();
	}

	public List<DetectionResult> Detect(Mat originalFrame)
	{
		using var resized = new Mat();
		Cv2.Resize(originalFrame, resized, new Size(InputWidth, InputHeight));

		var tensor = new DenseTensor<float>(new[] { 1, 3, InputHeight, InputWidth });

		unsafe {
			for (int y = 0; y < InputHeight; y++) {
				byte* rowPtr = (byte*)resized.Ptr(y);
				for (int x = 0; x < InputWidth; x++) {
					// OpenCV is BGR. YOLO expects RGB.
					float b = rowPtr[x * 3 + 0] / 255.0f;
					float g = rowPtr[x * 3 + 1] / 255.0f;
					float r = rowPtr[x * 3 + 2] / 255.0f;

					tensor[0, 0, y, x] = r; 
					tensor[0, 1, y, x] = g; 
					tensor[0, 2, y, x] = b; 
				}
			}
		}

		var inputs = new List<NamedOnnxValue> {
			NamedOnnxValue.CreateFromTensor(_inputName, tensor)
		};

		using var results = _session.Run(inputs);

		// Post-Process (YOLO26 NMS-Free Output)
		// Expected Output Shape: [1, NumDetections, 6]
		// 6 values: [x_center, y_center, width, height, confidence, class_id]
		
		var detections = new List<DetectionResult>();
		var outputTensor = results.First().AsTensor<float>();
		
		int numDetections = outputTensor.Dimensions[1];
		int numAttributes = outputTensor.Dimensions[2];

		// Scaling factors to map 640x640 back to Original Image Size
		float scaleX = (float)originalFrame.Width / InputWidth;
		float scaleY = (float)originalFrame.Height / InputHeight;

		for (int i = 0; i < numDetections; i++) {
			// Extract Confidence (Index 4)
			float confidence = outputTensor[0, i, 4];
			
			if (confidence < 0.4f) {
				continue;
			}

			// Extract Coordinates (Indices 0-3)
			float x = outputTensor[0, i, 0];
			float y = outputTensor[0, i, 1];
			float w = outputTensor[0, i, 2];
			float h = outputTensor[0, i, 3];
			
			// Extract Class ID (Index 5)
			int classId = (int)outputTensor[0, i, 5];

			// Convert Center-X/Y to Top-Left X/Y
			// And scale up to original resolution
			int x1 = (int)((x - w / 2) * scaleX);
			int y1 = (int)((y - h / 2) * scaleY);
			int width = (int)(w * scaleX);
			int height = (int)(h * scaleY);

			// Safety check for image bounds
			x1 = Math.Max(0, x1);
			y1 = Math.Max(0, y1);

			// Map Class ID to String Label
			string labelName = classId >= 0 && classId < _classes.Length 
				? _classes[classId] 
				: $"Unknown({classId})";

			detections.Add(new DetectionResult {
				Label = labelName,
				Confidence = confidence,
				IsDefect = true,
				Box = new Rect(x1, y1, width, height)
			});
		}

		return detections;
	}

	public void Dispose() {
		_session?.Dispose();
	}
}
