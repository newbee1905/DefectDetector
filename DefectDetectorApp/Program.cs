using System;
using System.IO;
using OpenCvSharp;

class Program {
	const string ModelPath = "../DefectDetectorModel/runs/detect/pcb-defect-detection/pcb_yolo263/weights/best.onnx";
	const string TestDataDir = "../DefectDetectorModel/PCB-Defect-11/test/images";
	const string OutputDir = "test_results";

	static void Main(string[] args) {
		Console.WriteLine("PCB Defect Detector (Test Mode)");

		if (!File.Exists(ModelPath)) {
			Console.WriteLine($"Error: Model not found at '{Path.GetFullPath(ModelPath)}'.");
			Console.WriteLine("Please run the Python script to export the ONNX model first.");
			return;
		}

		if (!Directory.Exists(TestDataDir)) {
			Console.WriteLine($"Error: Test data directory not found at '{Path.GetFullPath(TestDataDir)}'.");
			return;
		}

		Directory.CreateDirectory(OutputDir);

		Console.WriteLine("Loading Model...");
		using var engine = new InferenceEngine(ModelPath);
		Console.WriteLine("Model Loaded.");

		var images = Directory
			.GetFiles(TestDataDir, "*.*", SearchOption.TopDirectoryOnly)
			.Where(f => f.EndsWith(".jpg") || f.EndsWith(".png") || f.EndsWith(".jpeg"));

		foreach (var imagePath in images) {
			string filename = Path.GetFileName(imagePath);
			Console.Write($"Processing {filename}... ");

			using var frame = Cv2.ImRead(imagePath);
			if (frame.Empty()) {
				Console.WriteLine("Failed to load image.");
				continue;
			}

			try {
				var results = engine.Detect(frame);
				Console.WriteLine($"Found {results.Count} defects.");

				foreach (var result in results) {
					Cv2.Rectangle(frame, result.Box, Scalar.Red, 2);
					
					var labelSize = Cv2.GetTextSize(result.Label, HersheyFonts.HersheySimplex, 0.5, 1, out int baseline);
					var labelRect = new Rect(result.Box.X, result.Box.Y - labelSize.Height - 5, labelSize.Width, labelSize.Height + 5);
					Cv2.Rectangle(frame, labelRect, Scalar.Red, -1); // Filled

					Cv2.PutText(
						frame,
						result.Label,
						new Point(result.Box.X, result.Box.Y - 5),
						HersheyFonts.HersheySimplex,
						0.5,
						Scalar.White,
						1
					);
				}

				string outputPath = Path.Combine(OutputDir, $"pred_{filename}");
				Cv2.ImWrite(outputPath, frame);
			} catch (Exception ex) {
				Console.WriteLine($"Error: {ex.Message}");
			}
		}

		Console.WriteLine($"\nProcessing complete. Check the '{OutputDir}' folder.");
	}
}
