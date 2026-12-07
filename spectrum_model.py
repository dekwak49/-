import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ChatGPT에게 여러 Gaussian 발광 피크를 이용한
# 입사광 모델링 방법을 질문하고 코드를 참고함.

# 파장 범위 및 발광 피크 설정
# 질문 요지: Gaussian 발광 피크로 입사광을 모델링할 때 파장 계산 간격과
# 중심 파장 간격은 어떻게 구분하는가?
# 답변 활용: 계산 격자는 1 nm, 중심 파장 간격은 20 nm로 설정하여 14개 기저를 구성한다.
wavelength = np.arange(400, 701, 1)
centers = np.arange(420, 681, 20)

# 질문 요지: Gaussian 선폭 FWHM과 표준편차 sigma의 관계는 무엇인가?
# 답변 활용: FWHM=20 nm를 표준편차로 변환하여 Gaussian 함수에 적용한다.
FWHM = 20
sigma = FWHM / (2 * np.sqrt(2 * np.log(2)))

# Gaussian 기저 함수 생성
# 답변 활용: NumPy 브로드캐스팅을 이용하여 각 파장과 중심 파장 사이의 차이를 계산한다.
# 여기서 각 기저는 최대 높이가 1이며, 면적을 1로 정규화한 것은 아니다.
basis = np.exp(
    -0.5 * (
        (wavelength[:, None] - centers[None, :]) / sigma
    )**2
)

# 그래프 작성
# 질문 요지: 모델링한 14개 Gaussian 기저를 어떻게 한 그래프에 표현하는가?
# 답변 활용: 반복문과 색상 배열로 각각의 기저 함수를 시각화한다.
plt.figure(figsize=(9, 4))

colors = plt.cm.turbo(
    np.linspace(0, 1, len(centers))
)

for i in range(len(centers)):
    plt.plot(
        wavelength,
        basis[:, i],
        color=colors[i],
        linewidth=1.8
    )

plt.xlabel("Wavelength (nm)")
plt.ylabel("Relative Intensity")
plt.title("Gaussian Basis Functions (N = 14)")
plt.xlim(400, 700)
plt.ylim(0, 1.1)
plt.grid(alpha=0.2)
plt.tight_layout()

# 답변 활용: 직접 실행하여 얻은 기저 함수 그래프를 발표 자료용 PNG로 저장한다.
plt.savefig(
    Path(__file__).parent / "Gaussian_basis.png",
    dpi=300
)

plt.show()