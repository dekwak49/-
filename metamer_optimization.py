import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from itertools import product
from pathlib import Path

folder = Path(__file__).resolve().parent
# ChatGPT에게 Gaussian 세기 계수의 제약조건을 유지하며 응답 차이를
# 최대화하는 방법을 질문했고, 부호 조합별 선형계획법을 참고하였다.
# 1. 데이터 전처리
# 질문 요지: 측정 파장 간격이 다른 인간 XYZ와 카메라 RGB 데이터를 어떻게 같은 격자에서 계산하는가?
# 답변 활용: 400~700 nm, 1 nm 계산 격자를 만들고 np.interp로 선형 보간한다.
# H와 C는 각각 인간과 카메라의 파장별 3성분 응답 배열이다.
wl = np.arange(400, 701, dtype=float)
cie = np.loadtxt(folder / 'CIE_xyz_1931_2deg.csv.csv', delimiter=',')
cam = np.loadtxt(folder / 'iPhone12ProMAX.txt')
H = np.column_stack([np.interp(wl, cie[:,0], cie[:,i]) for i in (1,2,3)])
C = np.column_stack([np.interp(wl, np.arange(400,701,10), cam[:,i]) for i in range(3)])
# 2. Gaussian 기저 및 사다리꼴 적분 가중치
# 질문 요지: 여러 Gaussian 발광 피크의 중첩으로 입사광을 어떻게 구성하는가?
# 답변 활용: 중심 파장 420~680 nm, 간격 20 nm, FWHM 20 nm인 14개 기저를 만든다.
centers = np.arange(420, 681, 20)
sigma = 20 / (2*np.sqrt(2*np.log(2)))
G = np.exp(-0.5*((wl[:,None]-centers)/sigma)**2)
# 질문 요지: 스펙트럼과 분광 감도 함수의 곱을 어떻게 수치적분하고 행렬로 표현하는가?
# 답변 활용: 사다리꼴 적분의 양 끝 가중치를 0.5로 설정한다(격자 간격 1 nm).
# area는 각 기저의 적분값이며 MH, MC는 각각 3x14 응답 행렬이다.
# 기저 자체는 면적 정규화하지 않고 최적화 제약에서 총 적분값을 1로 맞춘다.
w = np.ones(wl.size); w[[0,-1]] = 0.5  # 간격 1 nm
area = w @ G
MH = H.T @ (w[:,None]*G)
MC = C.T @ (w[:,None]*G)
n = len(centers)

# 3. 응답 일치 및 총 복사량 조건을 만족하며 L1 응답 차이 최대화
# |d1|+|d2|+|d3| = max_s(s @ d), s_i = +/-1.
# 질문 요지: 인간 XYZ가 같으면서 카메라 RGB 차이가 최대인 경우와 그 반대 경우를 어떻게 구하는가?
# 답변 활용: scipy.optimize.linprog로 두 스펙트럼의 28개 계수를 계산한다.
# match는 일치시킬 응답 행렬이며 target은 차이를 최대화할 응답 행렬이다.
def optimize(match, target):
    # 답변 활용: match@(a-b)=0 및 area@a=area@b=1 조건을 등식 제약으로 구성한다.
    Aeq = np.vstack([np.hstack([match,-match]),
                     np.r_[area,np.zeros(n)],
                     np.r_[np.zeros(n),area]])
    beq = np.r_[np.zeros(3),1.,1.]
    best = None
    # 질문 요지: 절댓값이 포함된 L1 응답 차이를 선형계획법으로 어떻게 최대화하는가?
    # 답변 활용: 세 응답 성분의 8가지 부호 조합을 각각 계산한다.
    # linprog는 최소화 함수이므로 목적함수 부호를 반대로 설정하고, bounds로 계수의 비음수 조건을 적용한다.
    for s in product([-1,1], repeat=3):
        q = np.asarray(s) @ target
        result = linprog(-np.r_[q,-q], A_eq=Aeq, b_eq=beq,
                         bounds=(0,None), method='highs')
        if not result.success:
            raise RuntimeError(result.message)
        # 답변 활용: 최적화 결과를 a와 b로 분리한 뒤 실제 L1 차이를 계산하고 가장 큰 해를 선택한다.
        a,b = np.split(result.x,2)
        score = np.sum(np.abs(target @ (a-b)))
        if best is None or score > best[0]:
            best = score,a,b
    return best

# 4. 동일 기준 백색(400~700 nm 균일 스펙트럼)으로 CIELAB 평가
# 추가 분석 코드: ChatGPT의 XYZ-CIELAB 변환 구현 도움을 받아 보조 색차를 계산한다.
# 균일 스펙트럼을 기준 백색으로 사용한다. 최종 발표의 핵심 지표는 XYZ/RGB L1 차이이다.
white = H.T @ w / np.sum(w)
def lab(xyz):
    t = xyz/white
    d = 6/29
    f = np.where(t>d**3,np.cbrt(t),t/(3*d*d)+4/29)
    return np.array([116*f[1]-16,500*(f[0]-f[1]),200*(f[1]-f[2])])

# 질문 요지: 최적화 결과의 제약조건 만족 여부와 응답 차이를 어떻게 검증하는가?
# 답변 활용: 스펙트럼을 재구성하고 XYZ/RGB를 다시 적분하여 응답을 계산한다.
# assert로 응답 일치 오차, 총 적분값, 비음수 조건을 확인한다.
def report(k, match, target):
    score,a,b = optimize(match,target)
    ia,ib = G@a,G@b
    ha,hb = H.T@(w*ia),H.T@(w*ib)
    ca,cb = C.T@(w*ia),C.T@(w*ib)
    err = np.max(np.abs(match@(a-b)))
    assert err < 1e-7 and np.allclose([w@ia,w@ib],1,atol=1e-7)
    assert min(a.min(),b.min()) >= -1e-9
    # 답변 활용: 터미널에 응답값, L1 차이, 일치 오차, 적분값과 피크별 복사량 비율을 출력한다.
    # 피크별 복사량 비율은 계수 자체가 아니라 계수와 기저 면적의 곱이다.
    print(f'\n=== Problem {k} ===')
    for label,v in [('XYZ A',ha),('XYZ B',hb),('RGB A',ca),('RGB B',cb)]:
        print(label, np.round(v,9))
    print('Matched response max error:',err)
    print('RGB L1:',np.sum(abs(ca-cb)))
    print('XYZ L1:',np.sum(abs(ha-hb)))
    print('Delta E76:',np.linalg.norm(lab(ha)-lab(hb)))
    print('Integrated intensity:',w@ia,w@ib)
    print('Peak centers and integrated fractions (A/B):')
    print(np.column_stack([centers,a*area,b*area]).round(6))
    # 질문 요지: 최적화된 두 스펙트럼을 한 그래프에서 어떻게 비교하는가?
    # 답변 활용: 실선과 점선으로 두 스펙트럼을 표현하고 PNG로 저장한다.
    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot(wl,ia,label='Spectrum A',lw=2)
    ax.plot(wl,ib,label='Spectrum B',lw=2,ls='--')
    ax.set(xlabel='Wavelength (nm)',ylabel='Normalized spectral intensity (1/nm)',title=f'Problem {k}: optimized spectra',xlim=(400,700))
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(folder/f'Problem_{k}_spectra.png',dpi=300)
    plt.show()
    plt.close(fig)
    # 질문 요지: 두 입사광의 XYZ와 RGB 응답을 어떻게 시각적으로 비교하는가?
    # 답변 활용: 시스템별로 서브플롯을 구성하고 A/B 응답을 나란한 막대그래프로 나타낸다.
    # plt.show()를 추가하여 VS Code에서 직접 실행한 그래프를 확인할 수 있도록 한다.
    fig,axes = plt.subplots(1,2,figsize=(8,3.6))
    for ax, labels, va,vb in [(axes[0],['X','Y','Z'],ha,hb),(axes[1],['R','G','B'],ca,cb)]:
        x=np.arange(3)
        ax.bar(x-.18,va,.36,label='A'); ax.bar(x+.18,vb,.36,label='B')
        ax.set_xticks(x,labels); ax.set_ylabel('Relative response'); ax.legend(); ax.grid(axis='y',alpha=.2)
    fig.tight_layout(); fig.savefig(folder/f'Problem_{k}_responses.png',dpi=300); plt.show()
    plt.close(fig)

# 답변 활용: 일치 행렬과 최적화 대상 행렬을 교환하여 두 연구 문제를 동일한 함수로 실행한다.
report(1,MH,MC)
report(2,MC,MH)

