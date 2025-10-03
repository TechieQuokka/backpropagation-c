# 역전파 (Backpropagation)

## 1. 역전파란?

역전파는 **출력층에서 입력층 방향으로** 오차를 전파하면서 각 가중치가 전체 오차에 미치는 영향을 계산하는 과정입니다.

**목표**: 각 가중치 $w$에 대해 $\frac{\partial E_{total}}{\partial w}$를 계산하여, 오차를 줄이는 방향으로 가중치를 업데이트합니다.

---

## 2. 핵심 원리: 연쇄법칙 (Chain Rule)

역전파의 핵심은 **미분의 연쇄법칙**입니다.

### 2.1 연쇄법칙 기본

만약 $y = f(u)$이고 $u = g(x)$라면:

$$\frac{dy}{dx} = \frac{dy}{du} \times \frac{du}{dx}$$

### 2.2 신경망에서의 적용

가중치 $w_5$에 대한 전체 오차의 미분:

$$\frac{\partial E_{total}}{\partial w_5} = \frac{\partial E_{total}}{\partial o_1} \times \frac{\partial o_1}{\partial z_3} \times \frac{\partial z_3}{\partial w_5}$$

각 단계를 거슬러 올라가며 미분을 계산합니다.

---

## 3. 시그모이드 함수의 미분

역전파에서 자주 사용되는 시그모이드 함수의 미분 공식:

$$\sigma'(x) = \sigma(x) \times (1 - \sigma(x))$$

**증명:**
```
σ(x) = 1/(1 + e^(-x))

σ'(x) = e^(-x)/(1 + e^(-x))²
      = [1/(1 + e^(-x))] × [e^(-x)/(1 + e^(-x))]
      = [1/(1 + e^(-x))] × [1 - 1/(1 + e^(-x))]
      = σ(x) × (1 - σ(x))
```

---

## 4. Step 1: 출력층 가중치 업데이트

![역전파 Step 1](https://wikidocs.net/images/page/37406/backpropagation_3.PNG)

출력층과 은닉층 사이의 가중치 $w_5, w_6, w_7, w_8$을 먼저 업데이트합니다.

### 4.1 가중치 $w_5$ 업데이트

**Step 1-1: $\frac{\partial E_{total}}{\partial w_5}$ 계산**

연쇄법칙을 적용하면:

$$\frac{\partial E_{total}}{\partial w_5} = \frac{\partial E_{total}}{\partial o_1} \times \frac{\partial o_1}{\partial z_3} \times \frac{\partial z_3}{\partial w_5}$$

**각 항을 계산:**

① $\frac{\partial E_{total}}{\partial o_1}$

$E_{total} = E_{o1} + E_{o2}$이고, $E_{o1} = \frac{1}{2}(target_{o1} - o_1)^2$이므로:

$$\frac{\partial E_{total}}{\partial o_1} = \frac{\partial E_{o1}}{\partial o_1} = -(target_{o1} - o_1)$$

② $\frac{\partial o_1}{\partial z_3}$

$o_1 = \sigma(z_3)$이므로 시그모이드 미분 공식 적용:

$$\frac{\partial o_1}{\partial z_3} = o_1 \times (1 - o_1)$$

③ $\frac{\partial z_3}{\partial w_5}$

$z_3 = w_5 \cdot h_1 + w_6 \cdot h_2$이므로:

$$\frac{\partial z_3}{\partial w_5} = h_1$$

**최종 결과:**

$$\frac{\partial E_{total}}{\partial w_5} = -(target_{o1} - o_1) \times o_1 \times (1 - o_1) \times h_1$$

### 4.2 수치 예시: $w_5$ 업데이트

[순전파 문서](./forward-propagation.md)에서 계산한 값 사용:
- $target_{o1} = 0.01$
- $o_1 = 0.606439$
- $h_1 = 0.506875$

**계산:**
```
∂E_total/∂w₅ = -(target_o1 - o₁) × o₁ × (1 - o₁) × h₁
              = -(0.01 - 0.606439) × 0.606439 × (1 - 0.606439) × 0.506875
              = -(-0.596439) × 0.606439 × 0.393561 × 0.506875
              = 0.596439 × 0.238649 × 0.506875
              ≈ 0.072165
```

**가중치 업데이트** (학습률 $\eta = 0.5$):

$$w_5^{new} = w_5^{old} - \eta \times \frac{\partial E_{total}}{\partial w_5}$$

```
w₅(new) = 0.40 - 0.5 × 0.072165
        = 0.40 - 0.036083
        ≈ 0.363917
```

### 4.3 나머지 출력층 가중치

같은 방법으로 $w_6, w_7, w_8$을 계산합니다:

**$w_6$ 업데이트:**
$$\frac{\partial E_{total}}{\partial w_6} = -(target_{o1} - o_1) \times o_1 \times (1 - o_1) \times h_2$$

**$w_7$ 업데이트:**
$$\frac{\partial E_{total}}{\partial w_7} = -(target_{o2} - o_2) \times o_2 \times (1 - o_2) \times h_1$$

**$w_8$ 업데이트:**
$$\frac{\partial E_{total}}{\partial w_8} = -(target_{o2} - o_2) \times o_2 \times (1 - o_2) \times h_2$$

---

## 5. Step 2: 은닉층 가중치 업데이트

![역전파 Step 2](https://wikidocs.net/images/page/37406/backpropagation_4.PNG)

입력층과 은닉층 사이의 가중치 $w_1, w_2, w_3, w_4$를 업데이트합니다.

### 5.1 가중치 $w_1$ 업데이트

**핵심 차이점**: $h_1$은 $o_1$과 $o_2$ **모두에** 영향을 미칩니다!

따라서:

$$\frac{\partial E_{total}}{\partial h_1} = \frac{\partial E_{o1}}{\partial h_1} + \frac{\partial E_{o2}}{\partial h_1}$$

**Step 2-1: $\frac{\partial E_{o1}}{\partial h_1}$ 계산**

연쇄법칙 적용:

$$\frac{\partial E_{o1}}{\partial h_1} = \frac{\partial E_{o1}}{\partial o_1} \times \frac{\partial o_1}{\partial z_3} \times \frac{\partial z_3}{\partial h_1}$$

각 항:
- $\frac{\partial E_{o1}}{\partial o_1} = -(target_{o1} - o_1)$
- $\frac{\partial o_1}{\partial z_3} = o_1 \times (1 - o_1)$
- $\frac{\partial z_3}{\partial h_1} = w_5$ ($z_3 = w_5 \cdot h_1 + w_6 \cdot h_2$이므로)

**Step 2-2: $\frac{\partial E_{o2}}{\partial h_1}$ 계산**

같은 방법으로:

$$\frac{\partial E_{o2}}{\partial h_1} = \frac{\partial E_{o2}}{\partial o_2} \times \frac{\partial o_2}{\partial z_4} \times \frac{\partial z_4}{\partial h_1}$$

각 항:
- $\frac{\partial E_{o2}}{\partial o_2} = -(target_{o2} - o_2)$
- $\frac{\partial o_2}{\partial z_4} = o_2 \times (1 - o_2)$
- $\frac{\partial z_4}{\partial h_1} = w_7$

**Step 2-3: 합치기**

$$\frac{\partial E_{total}}{\partial h_1} = [-(target_{o1} - o_1) \times o_1 \times (1-o_1) \times w_5] + [-(target_{o2} - o_2) \times o_2 \times (1-o_2) \times w_7]$$

**Step 2-4: $\frac{\partial E_{total}}{\partial w_1}$ 계산**

이제 $w_1$까지 연결:

$$\frac{\partial E_{total}}{\partial w_1} = \frac{\partial E_{total}}{\partial h_1} \times \frac{\partial h_1}{\partial z_1} \times \frac{\partial z_1}{\partial w_1}$$

추가 항:
- $\frac{\partial h_1}{\partial z_1} = h_1 \times (1 - h_1)$ (시그모이드 미분)
- $\frac{\partial z_1}{\partial w_1} = x_1$ ($z_1 = w_1 \cdot x_1 + w_2 \cdot x_2$이므로)

### 5.2 수치 예시: $w_1$ 업데이트

**Step 1: $\frac{\partial E_{o1}}{\partial h_1}$ 계산**

```
∂E_o1/∂h₁ = -(target_o1 - o₁) × o₁ × (1 - o₁) × w₅
          = -(0.01 - 0.606439) × 0.606439 × 0.393561 × 0.40
          = 0.596439 × 0.238649 × 0.40
          ≈ 0.057002
```

**Step 2: $\frac{\partial E_{o2}}{\partial h_1}$ 계산**

```
∂E_o2/∂h₁ = -(target_o2 - o₂) × o₂ × (1 - o₂) × w₇
          = -(0.99 - 0.630439) × 0.630439 × 0.369561 × 0.50
          = -0.359561 × 0.233053 × 0.50
          ≈ -0.041884
```

**Step 3: 합치기**

```
∂E_total/∂h₁ = 0.057002 + (-0.041884)
             = 0.015118
```

**Step 4: $w_1$까지 역전파**

```
∂E_total/∂w₁ = ∂E_total/∂h₁ × h₁ × (1 - h₁) × x₁
             = 0.015118 × 0.506875 × 0.493125 × 0.05
             ≈ 0.000189
```

**가중치 업데이트** (학습률 $\eta = 0.5$):

```
w₁(new) = 0.15 - 0.5 × 0.000189
        = 0.15 - 0.000095
        ≈ 0.149905
```

### 5.3 나머지 은닉층 가중치

같은 방법으로 $w_2, w_3, w_4$를 계산합니다.

---

## 6. 최종 결과

![최종 업데이트 결과](https://wikidocs.net/images/page/37406/backpropagation_5.PNG)

### 6.1 업데이트된 가중치

**출력층 가중치:**
- $w_5: 0.40 → 0.363917$
- $w_6: 0.45 → 0.408666$
- $w_7: 0.50 → 0.511301$
- $w_8: 0.55 → 0.561370$

**은닉층 가중치:**
- $w_1: 0.15 → 0.149905$
- $w_2: 0.20 → 0.199810$
- $w_3: 0.25 → 0.249751$
- $w_4: 0.30 → 0.299502$

### 6.2 오차 감소 확인

업데이트된 가중치로 다시 순전파를 수행하면:

**초기 오차:**
- $E_{total} = 0.242512$

**1회 학습 후 오차:**
- $E_{total} = 0.232127$ (감소!)

반복 학습을 통해 오차는 계속 줄어듭니다.

---

## 7. 역전파 알고리즘 정리

### 7.1 전체 과정

1. **순전파**: 입력 → 출력 방향으로 예측값 계산
2. **오차 계산**: 예측값과 실제값의 차이(MSE) 계산
3. **역전파**: 출력 → 입력 방향으로 각 가중치의 기울기 계산
   - 출력층 가중치 기울기 계산
   - 은닉층 가중치 기울기 계산
4. **가중치 업데이트**: $w_{new} = w_{old} - \eta \times \frac{\partial E}{\partial w}$
5. **반복**: 1~4 과정을 여러 번 반복

### 7.2 핵심 공식

**출력층 가중치 ($w_5$ 예시):**

$$\frac{\partial E_{total}}{\partial w_5} = -(target_{o1} - o_1) \times o_1 \times (1-o_1) \times h_1$$

**은닉층 가중치 ($w_1$ 예시):**

$$\frac{\partial E_{total}}{\partial w_1} = \left[\sum_{i} \frac{\partial E_{total}}{\partial o_i} \times \frac{\partial o_i}{\partial z_i} \times \frac{\partial z_i}{\partial h_1}\right] \times h_1 \times (1-h_1) \times x_1$$

### 7.3 학습률 (Learning Rate)

- 기호: $\eta$ (eta)
- 역할: 가중치를 얼마나 크게 변경할지 결정
- 값이 너무 크면: 학습이 불안정 (발산 가능)
- 값이 너무 작으면: 학습이 너무 느림
- 일반적 범위: 0.001 ~ 0.1

---

## 8. 역전파의 의미

### 8.1 왜 "역"전파인가?

신경망의 방향과 **반대로** (출력 → 입력) 오차를 전파하기 때문입니다.

### 8.2 왜 중요한가?

- **효율적**: 한 번의 역전파로 모든 가중치의 기울기를 계산
- **정확함**: 수학적으로 정확한 기울기 계산
- **확장 가능**: 깊은 신경망(Deep Neural Network)에도 동일하게 적용

### 8.3 연쇄법칙의 힘

각 층의 미분을 곱하는 방식으로, 복잡한 신경망에서도 기울기를 효율적으로 계산할 수 있습니다.

---

## 9. 정리

역전파는 다음 3단계로 요약됩니다:

1. **연쇄법칙 적용**: $\frac{\partial E}{\partial w} = \frac{\partial E}{\partial o} \times \frac{\partial o}{\partial z} \times \frac{\partial z}{\partial w}$

2. **각 항 계산**:
   - 오차의 미분: $\frac{\partial E}{\partial o}$
   - 활성화 함수의 미분: $\frac{\partial o}{\partial z}$
   - 가중합의 미분: $\frac{\partial z}{\partial w}$

3. **가중치 업데이트**: $w_{new} = w_{old} - \eta \times \frac{\partial E}{\partial w}$

이 과정을 반복하면 신경망이 점점 더 정확한 예측을 하게 됩니다!

---

이전 문서: [순전파 (Forward Propagation)](./forward-propagation.md)
