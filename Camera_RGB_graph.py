import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ChatGPT에게 스마트폰 카메라의 RGB 분광 감도
# 실측 데이터를 불러오고 그래프로 나타내는 방법을 질문함.
# 답변을 참고하여 파장 배열 생성, RGB 데이터 추출,
# 그래프 시각화 코드를 구성함.

# 1. 데이터 불러오기
# 질문 요지: iPhone 12 Pro Max의 TXT 분광 감도 데이터를 어떻게 읽는가?
# 답변 활용: np.loadtxt로 세 채널의 측정값을 읽는다.
folder = Path(__file__).parent
data = np.loadtxt(folder / 'iPhone12ProMAX.txt')

# 2. 파장 배열 생성 (400~700 nm, 10 nm 간격)
# 답변 활용: 데이터의 측정 조건에 맞추어 400~700 nm, 10 nm 간격의 파장 배열을 만든다.
wavelength = np.arange(400, 701, 10)

# 3. RGB 채널별 분광 감도 추출
# 답변 활용: TXT의 세 열을 R, G, B 채널별 배열로 분리한다.
R = data[:, 0]
G = data[:, 1]
B = data[:, 2]

# 4. 그래프 작성
# 질문 요지: RGB 분광 감도 함수를 파장에 따라 비교하는 그래프를 어떻게 그리는가?
# 답변 활용: 세 채널을 한 그래프에 표시하고 축과 범례를 설정한다.
plt.figure(figsize=(7, 4.5))

plt.plot(wavelength, R, color='red',
         linewidth=2, label=r'$S_R(\lambda)$')

plt.plot(wavelength, G, color='green',
         linewidth=2, label=r'$S_G(\lambda)$')

plt.plot(wavelength, B, color='blue',
         linewidth=2, label=r'$S_B(\lambda)$')

plt.xlabel('Wavelength (nm)', fontsize=12)
plt.ylabel('Relative Spectral Sensitivity', fontsize=12)

plt.title('iPhone 12 Pro Max RGB Spectral Sensitivity',
          fontsize=12)

plt.xlim(380, 780)
plt.ylim(0, 1.1)

plt.legend(fontsize=11)
plt.grid(alpha=0.2)
plt.tight_layout()

# 5. PPT 삽입용 이미지 저장
# 답변 활용: 직접 실행하여 얻는 그래프를 300 dpi PNG로 저장한다.
plt.savefig(folder / 'Camera_RGB_graph.png',
            dpi=300, bbox_inches='tight')

plt.show()
