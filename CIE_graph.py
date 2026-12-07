import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ChatGPT에게 CIE 1931 XYZ CSV 파일에서
# 파장과 색상 대응 함수 데이터를 추출하고
# 그래프로 시각화하는 방법을 질문함.
# 답변을 참고하여 데이터 처리 및 그래프 작성 코드를 구성함.

# 1. 데이터 불러오기
# 질문 요지: CIE 1931 CSV에서 파장과 XYZ 데이터를 어떻게 읽는가?
# 답변 활용: Path로 현재 코드의 폴더를 지정하고 np.loadtxt로 쉼표 구분 데이터를 읽는다.
folder = Path(__file__).parent
data = np.loadtxt(
    folder / 'CIE_xyz_1931_2deg.csv.csv',
    delimiter=','
)

# 2. 각 열의 데이터 추출
# 답변 활용: 0번째 열을 파장으로, 1~3번째 열을 x_bar, y_bar, z_bar로 분리한다.
wavelength = data[:, 0]
x_bar = data[:, 1]
y_bar = data[:, 2]
z_bar = data[:, 3]

# 3. 그래프 작성
# 질문 요지: XYZ 색상 대응 함수 세 개를 한 그래프에 어떻게 나타내는가?
# 답변 활용: plt.plot으로 세 함수를 그리고 축, 범례, 표시 범위를 설정한다.
plt.figure(figsize=(7, 4.5))

plt.plot(wavelength, x_bar, color='red',
         linewidth=2, label=r'$\bar{x}(\lambda)$')

plt.plot(wavelength, y_bar, color='green',
         linewidth=2, label=r'$\bar{y}(\lambda)$')

plt.plot(wavelength, z_bar, color='blue',
         linewidth=2, label=r'$\bar{z}(\lambda)$')

plt.xlabel('Wavelength (nm)', fontsize=12)
plt.ylabel('Color Matching Function', fontsize=12)
plt.title('CIE 1931 XYZ Color Matching Functions')

plt.xlim(380, 780)
plt.ylim(0, 1.9)

plt.legend(fontsize=11)
plt.grid(alpha=0.2)
plt.tight_layout()

# 4. PPT 삽입용 이미지 저장
# 답변 활용: 발표 자료에 사용할 그래프를 300 dpi PNG로 저장하고 화면에 표시한다.
plt.savefig(folder / 'CIE_XYZ_graph.png',
            dpi=300, bbox_inches='tight')

plt.show()
