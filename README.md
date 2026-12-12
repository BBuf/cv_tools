# Computer vision conversion and deployment tools

Four small utilities from earlier YOLO and Caffe projects. Each entry links to the code that reads the input and produces the result.

| Task | Input | Output |
| --- | --- | --- |
| [Cluster YOLO anchors](yolo-cluster-anchors.py) | LabelImg/Pascal VOC XML annotations with image sizes and boxes | Anchor dimensions scaled to the configured input size, aspect ratios and average IoU |
| [Fold batch normalization into Caffe weights](merge_bn.py) | Network `.prototxt` and matching `.caffemodel` | An inference graph and folded weights |
| [Freeze a Darknet model for TensorFlow](darknet2pb/convert_weights_pb.py) | Darknet weights and a class-name file | Frozen TensorFlow `.pb` graph |
| [Run YOLOv3-tiny with TensorRT 6](trt_yolov3_tiny.cpp) | A detector engine or ONNX model and an input image | Bounding boxes drawn on the image |

## Try the anchor experiment

Use Python 3 with NumPy. The [four annotated rectangles](examples/voc/shapes.xml) are synthetic. No image file is needed because the script reads the image dimensions and box coordinates from XML.

```sh
python -m pip install numpy
python yolo-cluster-anchors.py examples/voc -k 2 --size 400 --seed 0
python -m unittest discover -s tests -v
```

```text
4 boxes, 2 anchors at 400x400
width   height  w/h
  50.00   50.00 1.00
 220.00  110.00 2.00
Mean best IoU: 0.7503
```

The first rectangle spans x = 5 to 25 and y = 15 to 25 on a 200 × 100 image. The script uses coordinate differences without adding one. Dividing width and height by the corresponding image dimensions gives (0.1, 0.1). Stretching to 400 × 400 makes this a 40 × 40 box. A resize that preserves aspect ratio and adds padding would instead produce 40 × 20. Use the same preprocessing convention as your detector.

| Box after stretching | Anchor with highest IoU | Intersection / union |
| --- | --- | ---: |
| 40 × 40 | 50 × 50 | 1,600 / 2,500 |
| 60 × 60 | 50 × 50 | 2,500 / 3,600 |
| 200 × 100 | 220 × 110 | 20,000 / 24,200 |
| 240 × 120 | 220 × 110 | 24,200 / 28,800 |

All shapes share a center for this calculation. Averaging the four ratios yields 0.7503. This measures how well anchor **sizes** cover these boxes. It cannot measure detection accuracy.

Try changing `-k 2` to `-k 1`. All assignments now equal zero on the first pass. Updating the coordinate-wise medians before checking convergence gives **130 × 80** and mean best IoU **0.3453**. An implementation that compares against zero-filled initial labels would stop at a random box.

Replace `examples/voc` with your XML directory. The script samples initial centers from distinct sizes, keeps repeated annotations in the median and IoU calculations, and prints anchors sorted by area. Choose at most as many anchors as distinct sizes. The seed controls initialization. Compare seeds on your data since the median update can converge to different solutions.

## Historical deployment tools

The TensorFlow exporter builds on [mystic123/tensorflow-yolo-v3](https://github.com/mystic123/tensorflow-yolo-v3). This repository adapts the [tiny network definition](darknet2pb/yolo_v3_tiny.py) for depthwise separable convolutions. See the [exporter notes](darknet2pb/README.md) for flags and the freeze procedure.

The remaining deployment examples use paths and framework versions from the original workstation. Check the dataset path, input dimensions and model locations in the tool you choose. The [original tool notes](https://github.com/BBuf/cv_tools/blob/87228a98e85cb9a6f1f9a15920d2af6a63113103/README.md) also link the anchor-clustering derivation.
