# 도로 영상에서 차량 검출과 거리 추정

TensorFlow의 SSD MobileNet으로 도로 영상에서 객체를 검출하고, 차선 폭과 카메라 위치를 이용해 차량 사이 거리를 추정하는 실험입니다.

![도로 위 차량 검출 데모](./video/dl-github.gif)

## 검출 화면과 거리 계산

```mermaid
flowchart TD
    frame["도로 사진 또는 영상 프레임"] --> ssd["SSD MobileNet · 객체 검출"]
    ssd --> boxes["COCO 라벨과 검출 상자"]
    boxes --> result["result · 검출 상자와 측정 영역"]
    calib["도로 위 네 점 · 차선 폭 · 카메라 높이"] --> result
    result --> warp["test1 · 측정 영역의 원근 변환"]
    boxes --> width["가까운 차량과 먼 차량의 상자 너비"]
    width --> gap["차량 사이 거리 추정값"]
    calib --> gap
```

## 샘플로 실행하기

1. 당시 환경은 Python 3.7.3, TensorFlow 1.13.1, OpenCV 3.4.1입니다. 실행 스크립트는 PyQt5, NumPy, Matplotlib, Pillow도 사용합니다.
2. [vehicle_detection_main.py](./vehicle_detection_main.py)의 `PATH_TO_CKPT`를 아래처럼 바꾸세요. 저장소에 들어 있는 모델의 폴더 이름은 `ssd_coco`입니다.

   ```python
   PATH_TO_CKPT = 'ssd_coco/frozen_inference_graph.pb'
   ```

3. 저장소 루트에서 `python vehicle_detection_main.py`를 실행합니다. 기본 입력은 [도로 사진 한 장](./video/qq1.jpg)이고, 객체 이름은 [COCO 라벨 맵](./data/mscoco_label_map.pbtxt)에서 읽습니다. GUI 창을 열 수 있는 환경이 필요합니다.

## 결과 읽기

`result` 창에는 검출 상자와 도로 위 측정 영역이, `test1` 창에는 해당 영역의 원근 변환 결과가 표시됩니다. 원본에는 `cv2.waitKey(0)`이 있어 프레임마다 키 입력을 기다립니다. OpenCV에서 첫 창을 찾을 수 없다는 오류가 나면 `setMouseCallback` 호출 전에 `cv2.namedWindow('result')`와 `cv2.namedWindow('test1')`로 두 창을 먼저 생성하세요.

다른 교통 영상을 사용하려면 `object_detection_function()`의 `video`와 함께 측정 영역의 네 좌표, 카메라 높이, 차선 간격도 영상에 맞추세요. 거리 계산은 이 값들에 의존합니다.

[차량 계수 참고 구현](https://github.com/ahmetozlu/vehicle_counting_tensorflow) · [객체 검출 참고 구현](https://github.com/ayooshkathuria/pytorch-yolo-v3)
