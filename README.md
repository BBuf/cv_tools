# Computer vision conversion and deployment tools

Four small utilities from earlier YOLO and Caffe projects. Each entry links to the code that reads the input and produces the result.

| Task | Input | Output |
| --- | --- | --- |
| [Cluster YOLO anchors](yolo-cluster-anchors.py) | LabelImg/Pascal VOC XML annotations with image sizes and boxes | Anchor dimensions scaled to the configured input size, aspect ratios and average IoU |
| [Fold batch normalization into Caffe weights](merge_bn.py) | Network `.prototxt` and matching `.caffemodel` | An inference graph and folded weights |
| [Freeze a Darknet model for TensorFlow](darknet2pb/convert_weights_pb.py) | Darknet weights and a class-name file | Frozen TensorFlow `.pb` graph |
| [Run YOLOv3-tiny with TensorRT 6](trt_yolov3_tiny.cpp) | A detector engine or ONNX model and an input image | Bounding boxes drawn on the image |

The TensorFlow exporter builds on [mystic123/tensorflow-yolo-v3](https://github.com/mystic123/tensorflow-yolo-v3). This repository adapts the [tiny network definition](darknet2pb/yolo_v3_tiny.py) for depthwise separable convolutions. See the [exporter notes](darknet2pb/README.md) for flags and the freeze procedure.

These historical examples use paths and framework versions from the original workstation. Check the dataset path, input dimensions and model locations in the tool you choose. The [original tool notes](https://github.com/BBuf/cv_tools/blob/87228a98e85cb9a6f1f9a15920d2af6a63113103/README.md) also link the anchor-clustering derivation.
