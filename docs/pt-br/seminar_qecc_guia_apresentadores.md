# Guia de Estudo para Apresentadores — Códigos de Correção de Erros Quânticos (QECC)

Material de apoio ao deck interativo [`seminar_qecc_slides.html`](./seminar_qecc_slides.html) (15 slides).  
Escrito em **linguagem simples** para preparação antes do seminário: explica o "porquê" de cada slide, traduz cada equação para português falado, mostra exatamente **o que clicar** nos simuladores ao vivo e antecipa perguntas da plateia.

**Grupo:** César Augusto Gomes de Souza · Fernanda Café Gonçalves · Pedro Bertucci Pius

---

## 1. A história do seminário em 30 segundos (fio condutor)

Antes de estudar os detalhes, tenha esta linha narrativa na cabeça — ela conecta **todos os 15 slides**:

1. **O problema (Slides 2–4):** Em computadores clássicos, corrigimos erros copiando bits (`0 → 000`) e olhando a maioria. Na mecânica quântica, **três leis bloqueiam essa estratégia**: não podemos copiar (*não clonagem*), erros são *contínuos* (infinitos ângulos) e *olhar* o qubit destrói a superposição (*colapso*).
2. **A virada teórica (Slides 5–6):** A própria álgebra linear salva o dia. Qualquer erro contínuo é uma mistura de só 4 blocos discretos (`I, X, Y, Z`), e **medir indiretamente** força o erro a virar um deles (*discretização*). Knill–Laflamme dão a "regra de ouro" exata para saber se um código consegue corrigir um conjunto de erros.
3. **As ferramentas e os códigos (Slides 7–10):** Em vez de lidar com vetores gigantes, descrevemos códigos com poucas verificações de paridade (*estabilizadores*). Construímos os códigos de **3 qubits** (*bit-flip* e *phase-flip*) e depois o menor código capaz de corrigir **qualquer** erro de 1 qubit: o **código perfeito `[[5, 1, 3]]`**.
4. **Como medir sem destruir + resultados reais (Slides 11–13):** O truque do *phase kickback* transfere o aviso do erro (*síndrome*) para qubits auxiliares (*ancillas*) sem vazar o estado lógico. Rodamos simulações Monte Carlo para ver isso na **esfera de Bloch** e descobrir até qual taxa de ruído `p*` vale a pena usar o código.
5. **Onde estamos hoje (Slides 14–15):** Como essas mesmas ideias aparecem no hardware de 2024–2025 (Google Willow, átomos neutros, qLDPC da IBM e *cat qubits*) e as 16 referências bibliográficas.

---

## 2. Controles rápidos do HTML e checklist pré-apresentação

### Atalhos de teclado do [`seminar_qecc_slides.html`](./seminar_qecc_slides.html)

| Tecla / Botão | O que faz |
|---|---|
| `←` `→` ou `Espaço` | Volta / avança slide |
| `Home` / `End` | Vai para o Slide 1 / Slide 15 |
| `G` | Abre a **grade de visão geral** (ótimo no Q&A para pular direto a qualquer slide) |
| `N` | Abre/fecha as **notas curtas do apresentador** na parte inferior |
| `T` | Alterna **tema claro / escuro** (em sala muito escura, o modo escuro cansa menos a vista; em projetor fraco, o claro costuma ter melhor contraste) |
| `F` | **Tela cheia** |
| `Ctrl` + `P` | Exporta todos os 15 slides para PDF (bom ter um PDF reserva!) |
| `#slide-8` na URL | Abre diretamente no slide desejado (ex.: `seminar_qecc_slides.html#slide-8`) |

### Checklist 5 minutos antes de apresentar
- [ ] O arquivo é **100% offline** (não precisa de internet), mas teste abrir no Chrome/Edge/Firefox do computador da sala.
- [ ] Clique em **Tela cheia (`F`)** e teste arrastar a esfera 3D no Slide 2 e no Slide 12 com o mouse/touchpad da sala.
- [ ] Escolha **claro ou escuro (`T`)** olhando para o projetor (não para a tela do notebook).
- [ ] Deixe um PDF exportado (`Ctrl+P`) como plano B caso falhe mouse ou navegador.
- [ ] **Importante:** quando terminar de mexer em um *slider*, clique fora dele antes de apertar `→` ou `Espaço` (com o foco dentro do *slider*, as setas movem o *slider* em vez de trocar de slide).

---

## 3. Sugestão de divisão para 3 apresentadores (~25–30 min)

> Ajuste os tempos proporcionalmente se o seminário for de 15–20 min (basta fazer 1 clique de demonstração por simulador em vez de vários).

| Bloco | Slides | Tema central | Tempo sugerido |
|---|---|---|---|
| **Apresentador 1** | **1 a 5** | Abertura, notação de Dirac, os 3 obstáculos (não clonagem, erros contínuos, colapso) e discretização | ~9–10 min |
| **Apresentador 2** | **6 a 10** | Knill–Laflamme, formalismo estabilizador, códigos de 3 qubits, limite de Hamming, `[[5,1,3]]` e enumerador de 1024 Paulis | ~9–10 min |
| **Apresentador 3** | **11 a 15** | *Phase kickback*, tomografia na esfera de Bloch, curvas de limiar (`p*`) e log-log, avanços experimentais (2024–2025) e referências | ~8–10 min |

---

## 4. Guia completo slide por slide

---

### Slide 1 — Capa: *Códigos de Correção de Erros Quânticos*
- **Tempo sugerido:** ~30 s
- **Ideia em 1 frase:** Apresentar o grupo, o tema e despertar curiosidade com a animação do código perfeito de 5 qubits.

#### Explicação simples
O diagrama animado à direita **não é só decoração**: ele mostra os 5 qubits físicos (`q0` a `q4`) do código `[[5, 1, 3]]` (que será explicado no Slide 9). O polígono azul gira destacando os 4 "sensores de erro" (estabilizadores `S0` a `S3`), que checam 4 qubits de cada vez e deixam 1 com identidade `I`.

#### Sugestão de fala
> "Olá! Hoje vamos apresentar Códigos de Correção de Erros Quânticos. Qubits reais são extremamente frágeis — qualquer vibração ou campo magnético altera o estado deles. Nossa pergunta hoje é: como proteger informação quântica *sem* poder copiá-la e *sem* poder olhar diretamente para ela? Esse pentágono animado aqui já é um spoiler do código perfeito de 5 qubits que vamos construir juntos."

#### Transição
> "Vamos começar vendo o roteiro e relembrando rapidinho a notação que vamos usar o tempo todo."

---

### Slide 2 — *Roteiro e Notação de Dirac na Prática*
- **Tempo sugerido:** ~1 min 30 s – 2 min
- **Ideia em 1 frase:** Mostrar os 5 blocos do seminário e alinhar a notação básica (`|ψ⟩`, `⟨ψ|`, produto tensorial e portas `X, Y, Z, H`) de forma visual.

#### Explicação simples
- **Esquerda (5 blocos):** leia rápido os títulos, só para a plateia saber onde está pisando.
- **Ket `|ψ⟩ = α|0⟩ + β|1⟩`:** é a forma de escrever um qubit como uma lista vertical de dois números complexos `(α, β)`. `|α|²` é a chance de medir `0` e `|β|²` é a chance de medir `1`. Como as chances somam 100%, `|α|² + |β|² = 1`.
- **Bra `⟨ψ|` e produto interno `⟨ψ|φ⟩`:** o *bra* é o vetor deitado com complexo conjugado (troca o sinal do `i`). O produto interno mede **o quanto dois estados se parecem**: dá `1` (em módulo) se forem o mesmo estado e `0` se forem totalmente distinguíveis (**ortogonais**).
- **Produto tensorial (*big-endian*):** quando temos vários qubits, escrevemos `|100⟩` em vez de `|1⟩⊗|0⟩⊗|0⟩`. Aqui `big-endian` só significa: **o qubit 0 é o da esquerda** (igual ao jeito normal de ler números binários: `100₂ = 4`).
- **Esfera de Bloch:** um "globo terrestre" para visualizar 1 qubit puro. Polo norte = `|0⟩`, polo sul = `|1⟩`, equador = superposições 50%/50% (como `|+⟩` e `|+i⟩`).
  - `θ` (latitude) controla as probabilidades `|α|²` e `|β|²`.
  - `φ` (longitude) controla a **fase relativa** (não muda as chances de `0` e `1`, mas é crucial para a interferência quântica!).
- **Matriz densidade `ρ = |ψ⟩⟨ψ|`:** outra forma de guardar o estado em uma tabelinha 2×2:
  - A **diagonal** guarda as probabilidades (`|α|²` e `|β|²`).
  - **Fora da diagonal** (`ρ₀₁ = αβ*`) mora a **coerência** — o que diferencia uma superposição quântica real de uma simples moeda clássica!

#### O que mostrar no elemento interativo (acima e abaixo da esfera)
Estado inicial: `θ = 1,15 rad`, `φ = 0,85 rad` → `|α|² = 70,4%`, `|β|² = 29,6%`, `|ρ₀₁| = 0,456` (mesmo estado do Notebook!).
1. **Arraste a esfera 3D** um pouco para mostrar que é interativa.
2. Clique em **`X`**: mostre que as probabilidades **trocam** (`70,4% ↔ 29,6%`) — é a inversão de bit (*bit-flip*).
3. Clique em **`Z`**: mostre que `|α|²` e `|β|²` **não mudam**, mas o **sinal fora da diagonal (`ρ₀₁`) inverte**! Esse é o *phase-flip* (erro de fase), que não existe em bits clássicos.
4. Clique em **`|0⟩`** e depois em **`H`**: a seta sai do polo norte e vai para `|+⟩` no equador (50% / 50%).

#### Transição
> "Com essa linguagem pronta, vamos enfrentar o primeiro grande obstáculo da correção de erros quânticos: por que não podemos simplesmente copiar um qubit?"

---

### Slide 3 — *Por que Não Podemos Copiar Qubits? (Não Clonagem)*
- **Tempo sugerido:** ~2 min
- **Ideia em 1 frase:** A mecânica quântica é linear e preserva ângulos entre estados; isso proíbe matematicamente fazer cópias de um qubit desconhecido.

#### Explicação simples
- **No mundo clássico:** para proteger o bit `b`, você faz cópias `b → bbb`. Se um virar (`010`), a votação por maioria recupera `0`.
- **Por que no quântico não dá? (Prova de 3 linhas — Eq. 1):**
  - Imagine uma máquina quântica copiadora `U` que pega qualquer `|ψ⟩` e um qubit em branco `|0⟩` e devolve `|ψ⟩|ψ⟩`.
  - Toda operação quântica fechada é **unitária** (`U†U = I`), o que na prática significa que ela **preserva o produto interno** (o "ângulo" entre dois estados).
  - Testando com dois estados `|ψ⟩` e `|φ⟩`, o produto interno *antes* de aplicar `U` é `⟨ψ|φ⟩` (porque `⟨0|0⟩ = 1`), e *depois* vira `⟨ψ|φ⟩ · ⟨ψ|φ⟩ = ⟨ψ|φ⟩²`.
  - Quais números são iguais ao próprio quadrado (`x = x²`)? **Apenas `0` e `1`!**
  - Conclusão: uma mesma máquina só consegue copiar estados **idênticos** (`|⟨ψ|φ⟩|=1`) ou **ortogonais** (`0`), como `|0⟩` e `|1⟩` — nunca uma superposição desconhecida!
- **A saída (Eq. 2):** em vez de **copiar** (`(α|0⟩+β|1⟩) ⊗ (α|0⟩+β|1⟩)`), nós **emaranhamos** a informação em vários qubits: `α|0⟩ + β|1⟩ ↦ α|0_L⟩ + β|1_L⟩` (por exemplo `α|000⟩ + β|111⟩`).
- **Tabela comparativa:** destaca os 4 contrastes entre ECC clássica e QECC (redundância, tipo de erro, diagnóstico e efeito da medição).

#### O que mostrar no elemento interativo (*CNOT Emaranhado vs. Clone Ideal*)
No estado inicial (`θ = 1,15`, `φ = 0,85`):
- **Barras azuis (`CNOT|ψ⟩|0⟩`):** só têm `|00⟩` (`0,70`) e `|11⟩` (`0,30`). Os termos cruzados `|01⟩` e `|10⟩` são **zero**!
- **Barras laranjas (`|ψ⟩⊗|ψ⟩`, clone ideal):** teriam `|00⟩` (`0,50`), `|01⟩` (`0,21`), `|10⟩` (`0,21`) e `|11⟩` (`0,09`).
- A sobreposição (fidelidade com o clone) é só **`0,5006`** (bem abaixo de 1!), e o peso faltante nos termos cruzados é **`0,4166`**.
1. Clique em **`|0⟩ (base)`** ou **`|1⟩ (base)`**: mostre que as barras empatam e a sobreposição vai para **`1,0000`** (verde!). Bits clássicos *podem* ser copiados.
2. Clique em **`|+⟩ (equador)`**: a sobreposição cai para **`0,5000`** (vermelho) — no equador a CNOT cria um estado de Bell emaranhado, não um clone!
3. *(Opcional)* Clique em **`Preset Notebook`** para voltar ao padrão.

#### Armadilha comum
- Se alguém perguntar *"Mas então a CNOT não copia `|0⟩` e `|1⟩`?"*, responda: **Sim!** Ela copia a *base* `{|0⟩, |1⟩}` porque são ortogonais. O que ela não copia é uma *superposição* desconhecida `α|0⟩ + β|1⟩`.

#### Transição
> "Beleza, não podemos copiar, mas podemos emaranhar. Só que ainda faltam dois obstáculos: erros contínuos e o colapso quando medimos."

---

### Slide 4 — *Erros Contínuos e Colapso sob Medição Direta*
- **Tempo sugerido:** ~2 min
- **Ideia em 1 frase:** Erros quânticos podem girar o qubit por *qualquer* ângulo (não só 0→1), e tentar ler um qubit diretamente apaga a coerência quântica.

#### Explicação simples
- **As 4 matrizes de Pauli (`I, X, Y, Z`):** são o "alfabeto" básico de 1 qubit.
  - `I`: não faz nada.
  - `X`: *bit-flip* (troca `|0⟩` e `|1⟩`, igual ao NOT clássico).
  - `Z`: *phase-flip* (mantém `|0⟩`, põe sinal `−` no `|1⟩`).
  - `Y = iXZ`: faz *bit-flip* e *phase-flip* ao mesmo tempo.
  - **As 3 leis-chave (decore essas, pois sustentam o resto do seminário!):**
    1. **Hermitianas (`P† = P`):** podem ser medidas fisicamente (têm autovalores reais).
    2. **Involuções (`P² = I`):** aplicar duas vezes cancela o erro! (`X·X = I`). Por isso **corrigir um erro de Pauli é só aplicar a mesma porta de novo** — e os autovalores são sempre `+1` ou `−1`.
    3. **Anticomutam (`PQ = −QP` para `P ≠ Q`):** trocar a ordem entre `X`, `Y` ou `Z` diferentes faz aparecer um sinal `−1` (ex.: `XZ = −ZX`). É esse sinal `−1` que dispara os alarmes de síndrome!
- **Desafio 2 — Erros contínuos (Eq. 3 e Eq. 4):**
  - **Eq. (3):** `U(θ, n̂)` é qualquer rotação na esfera de Bloch por um ângulo contínuo `θ` em torno de qualquer eixo `n̂`. Em vez de 1 erro possível (virar o bit), há **infinitos**!
  - **Eq. (4) — Canal CPTP (operadores de Kraus `E_k`):** quando o qubit interage com o ambiente (ruído real/estocástico), o estado vira uma mistura estatística `ℰ(ρ) = ∑ E_k ρ E_k†`. "CPTP" só garante que a conta continua sendo física (probabilidades positivas e somando 1, mesmo se o qubit estiver emaranhado com outro).
- **Desafio 3 — Colapso projetivo:** em `α|000⟩ + β|111⟩`, se tentarmos ler o qubit 0 para "checar se deu erro", a superposição colapsa imediatamente para `|000⟩` ou `|111⟩`.

#### O que mostrar no elemento interativo (*Colapso Projetivo*)
O quadrado 2×2 mostra o miolo relevante (`|000⟩` e `|111⟩`) da matriz densidade `ρ` (8×8):
- Azul (`ρ₀₀ = 0,7042`) e roxo (`ρ₇₇ = 0,2958`) são as probabilidades.
- Verdes (`|ρ₀₇| = |ρ₇₀| = 0,4564`) são a **coerência** (guardam a fase `φ = 0,85 rad`).
1. Clique em **`Medir qubit 0 (1 shot)`**: mostra o colapso para `1,0000` em um canto e **`0,0000`** no resto — toda informação sobre `(α, β)` sumiu!
2. Clique em **`Média do ensemble`**: diga *"E se eu medir e NÃO olhar o resultado?"* — mesmo assim, as populações continuam `0,7042` e `0,2958`, mas as duas células fora da diagonal vão a **`0,0000`** (barra verde zera!). A coerência morreu.

#### Transição
> "Parece impossível: não pode copiar, há infinitos erros contínuos e não pode medir os qubits. Como a correção de erros quânticos resolve o problema do *contínuo*? É o primeiro grande resultado teórico, no próximo slide."

---

### Slide 5 — *Discretização Projetiva na Base de Pauli*
- **Tempo sugerido:** ~2 min
- **Ideia em 1 frase:** Não precisamos corrigir infinitos erros — ao medir a síndrome, a própria mecânica quântica "arredonda" (projeta) qualquer erro contínuo em `I`, `X`, `Y` ou `Z`.

#### Explicação simples
- **Base ortogonal (Eq. 5):** assim como qualquer vetor 3D pode ser escrito como combinação de `(x̂, ŷ, ẑ)`, **qualquer** matriz 2×2 (qualquer erro contínuo de 1 qubit!) pode ser escrita como soma de `I`, `X`, `Y` e `Z`:
  - `E_k = c_I I + c_X X + c_Y Y + c_Z Z`
  - O "produto interno de Hilbert–Schmidt" `Tr(A†B)` é só a versão de produto escalar para matrizes. Como `I, X, Y, Z` são ortogonais entre si, cada coeficiente é achado facilmente por `c_P = ½ Tr(P E_k)`.
- **Em `n` qubits (Eq. 6):** um erro contínuo aplicado ao estado lógico `|ψ_L⟩` cria uma **superposição** de "sem erro" + "erro `X`" + "erro `Y`" + "erro `Z`".
- **O "pulo do gato" (discretização):** quando medimos a síndrome (veremos o circuito no Slide 11), a medição pergunta *"qual erro discreto aconteceu?"*. O sistema **colapsa** em um único ramo:
  - Com chance `|c_I|²`, o próprio ato de medir **conserta o estado sozinho** (cai em `|ψ_L⟩`)!
  - Com chance `|c_X|²`, vira um erro `X` puro — e aí basta aplicar `X` para recuperar `|ψ_L⟩` com fidelidade **100%**!
  - Mesma coisa para `Y` e `Z`.
- **Analogia:** é como um teclado musical com *auto-tune* quântico: mesmo que o ruído desfoque a nota continuamente entre duas teclas, medir a síndrome força o sistema a cair exatamente em uma tecla discreta que sabemos corrigir.

#### O que mostrar no elemento interativo (*Digitalizador SU(2)*)
No preset do Notebook (`θ = 0,73 rad`, eixo `(0,40; −0,70; 0,55)` no qubit 2 do `[[5,1,3]]`):
- Mostre as 4 barras: `IIIII` (`87,26%`), `IIXII` (`2,14%`), `IIYII` (`6,55%`), `IIZII` (`4,05%`). Repare que cada ramo tem uma **síndrome diferente** (`0000`, `1100`, `1110`, `0010`) e que `∑|c_P|² = 1,0000`.
1. Arraste **`θ`** para perto de `2,0` para mostrar as barras de `X, Y, Z` crescendo (rotação maior = mais chance de disparar erro).
2. Clique em **`Sortear medição das 4 ancillas`** 2 ou 3 vezes! Destaque o retângulo verde lá embaixo: **não importa qual ramo foi sorteado**, depois de aplicar a recuperação correspondente, a fidelidade final é sempre **`F = 1,000000000000`**.

#### Transição
> "Sabemos que basta corrigir uma base discreta de erros. Mas *quando* um código realmente consegue fazer isso sem vazar `(α, β)`? Quem responde é o Teorema de Knill–Laflamme."

---

### Slide 6 — *Condições de Knill–Laflamme*
- **Tempo sugerido:** ~2 min 30 s
- **Ideia em 1 frase:** Um código corrige um conjunto de erros se, e somente se, (1) palavras-código diferentes continuam distinguíveis depois do erro e (2) o erro não revela se o estado era `|0_L⟩` ou `|1_L⟩`.

#### Explicação simples
A Eq. (7) parece assustadora à primeira vista, mas leia como um **simples produto interno** entre dois estados depois do erro: `(E_a |i_L⟩)† (E_b |j_L⟩) = C_{ab} δ_{ij}`.

Ela exige apenas **duas coisas de bom senso**:
1. **Quando `i ≠ j` (`M01 = 0`):** `|0_L⟩` com erro `E_a` e `|1_L⟩` com erro `E_b` precisam continuar **ortogonais** (produto interno zero). Se se sobrepusessem, o decodificador confundiria um `0` corrompido com um `1` corrompido!
2. **Quando `i = j` (`M00 = M11 = C_{ab}`):** o resultado **não pode depender de `i`** (tem que dar o mesmo número para `|0_L⟩` e para `|1_L⟩`!). Por quê? Se desse `+1` para `|0_L⟩` e `−1` para `|1_L⟩`, o ambiente (ou nossa medição de síndrome) descobriria qual estado lógico estávamos guardando — e isso **destrói a superposição**!
- **Sesquilinearidade (por que o contínuo vem de graça):** a fórmula é linear em `E_b` e antilinear em `E_a`. Então, se ela vale para a base discreta `{I, X, Y, Z}`, ela vale automaticamente para **qualquer combinação linear contínua** deles!
- **Não degenerado:** quando `C_{ab}` é a matriz identidade (`1` na diagonal, `0` fora), cada erro joga o código em um "cômodo" completamente separado.
- **Tabela à esquerda:** nossos testes numéricos mostram erro zero (ou `10⁻¹⁷`/`10⁻³¹`, ruído de arredondamento de ponto flutuante!) para *bit-flip* 3q, *phase-flip* 3q e `[[5,1,3]]` — e **falha total (`2,000`)** quando tentamos colocar um erro de fase `ZII` no código *bit-flip* de 3 qubits.

#### O que mostrar no elemento interativo (*Inspetor de Matrizes*)
1. Comece na aba **`Bit-flip 3q (C)`**: matriz identidade `4×4` bonita — `1` na diagonal azul, `0` fora.
2. Clique em **`[[5,1,3]] 16×16 (C)`**: identidade `16×16` perfeita (1 sem erro + 15 erros de peso 1)!
3. Clique em **`Bit-flip + ZII (Δ)`**: **momento estrela do slide!** Mostre as duas células vermelhas `2` em `(III, ZII)` e `(ZII, III)`. Passe o mouse em `(III, ZII)` e leia a barra inferior: `M₀₀ = +1,0 | M₁₁ = −1,0 | Δ = 2,0 (VIOLAÇÃO!)`.
   - *Por quê?* Porque `ZII|000⟩ = +|000⟩`, mas `ZII|111⟩ = −|111⟩`. O erro `Z` "enxerga" a diferença entre `0` e `1`!

#### Transição
> "Testar matrizes 2ⁿ × 2ⁿ funciona para 3 ou 5 qubits, mas para 100 qubits seria impossível (`2¹⁰⁰` amplitudes!). Precisamos de uma linguagem compacta: o formalismo estabilizador."

---

### Slide 7 — *Formalismo Estabilizador e Regra de Paridade*
- **Tempo sugerido:** ~2 min
- **Ideia em 1 frase:** Em vez de descrever o código listando vetores gigantes, definimos o código por **regras de checagem** (`S_m |ψ⟩ = +|ψ⟩`) — e saber se um erro dispara o alarme é só contar se o número de conflitos é **par ou ímpar**.

#### Explicação simples
- **Notação `[[n, k, d]]` (colchetes duplos = código quântico):**
  - `n`: quantos qubits **físicos** usamos.
  - `k`: quantos qubits **lógicos** (protegidos) guardamos.
  - `d`: **distância** — o menor tamanho (peso) de um erro que consegue enganar todos os sensores e alterar o dado lógico sem ser notado.
- **O que é um estabilizador `S_m`? (Eq. 8):** é um operador de Pauli que "deixa o código em paz" (`S_m |ψ⟩ = +|ψ⟩`). O código `𝒞` é o conjunto de todos os estados que passam em **todos** os `r = n − k` testes com resultado `+1`.
  - Eles precisam **comutar** entre si (`S_i S_j = S_j S_i`) para podermos medir todos ao mesmo tempo sem um bagunçar o outro.
  - `−I` não pode estar no grupo, porque `−|ψ⟩ = |ψ⟩` só tem solução trivial `|ψ⟩ = 0` (código vazio!).
- **Contagem de dimensão (o bloquinho visual):** cada regra independente corta a dimensão do espaço **pela metade** (fica só o lado `+1`, descarta o `−1`). Em `n = 5` qubits, começamos em `2⁵ = 32` dimensões; após `4` geradores, sobra `32 / 2⁴ = 2` dimensões — exatamente **1 qubit lógico** (`|0_L⟩` e `|1_L⟩`)!
- **Fórmula `t = ⌊(d−1)/2⌋`:** quantos erros o código **corrige**. Ex.: `d = 3 ⇒ t = 1` (corrige 1 erro); `d = 2 ⇒ t = 0` (só *detecta*, não corrige!).
- **Regra de paridade (como testar comutação de cabeça!):** compare duas cadeias de Pauli letra por letra. Ignore onde houver `I` ou letras iguais (`X` com `X`). Conte quantas posições têm letras **diferentes** e **≠ I** (ex.: `X` com `Z`):
  - **Par** → `(+1)` → **comutam** (alarme **0**, silencioso).
  - **Ímpar** → `(−1)` → **anticomutam** (alarme **1**, disparou!).

#### O que mostrar no elemento interativo (*Calculadora de Comutação de Pauli*)
1. Estado inicial **`S₀ vs S₁`** (`XZZXI` vs `IXZZX`): aponte as 2 caixinhas vermelhas (`q1` e `q3`). `2` é **par** → `(-1)² = +1` → **comutam!** Por isso podem ser estabilizadores do mesmo código.
2. Clique em **`X₀ vs S₃`** (`XIIII` vs `ZXIXZ`): 1 conflito em `q0` (ímpar) → `−1` → **síndrome = 1** (S₃ detecta erro `X` no qubit 0!).
3. Clique em **`X_L vs Z_L`** (`XXXXX` vs `ZZZZZ`): 5 conflitos (ímpar) → anticomutam, exatamente como `X` e `Z` de 1 qubit devem fazer!
4. Clique em uma letra grande (`X`/`Z`) para mostrar que qualquer posição pode ser ciclada `I → X → Y → Z` ao vivo.

#### Transição
> "Vamos aplicar imediatamente esse formalismo nos dois códigos mais simples que existem: os códigos de 3 qubits."

---

### Slide 8 — *Códigos de 3 Qubits: Bit-Flip e Phase-Flip*
- **Tempo sugerido:** ~2 min 30 s
- **Ideia em 1 frase:** Com 3 qubits e 2 verificações de paridade corrigimos 1 erro `X` (*bit-flip*) **ou** 1 erro `Z` (*phase-flip*) — mas não ambos, e 2 erros simultâneos causam erro lógico (*aliasing*).

#### Explicação simples
- **Código *Bit-Flip* (Eq. 9):**
  - `|0_L⟩ = |000⟩`, `|1_L⟩ = |111⟩`.
  - Estabilizadores: `ZZI` (pergunta *"q0 e q1 são iguais?"*) e `IZZ` (*"q1 e q2 são iguais?"*). Note que isso **não revela** se são `00` ou `11` — só se concordam!
  - Se só `ZZI` reclamar (`10`) → o culpado é `q0`. Se os dois reclamarem (`11`) → o culpado é `q1` (o do meio!). Se só `IZZ` reclamar (`01`) → o culpado é `q2`.
- **Código *Phase-Flip* (Eq. 10):**
  - É o irmão gêmeo ("dual") do *bit-flip*: basta aplicar Hadamard `H` nos 3 qubits!
  - `|0_L⟩ = |+++⟩`, `|1_L⟩ = |−−−⟩`, estabilizadores `XXI` e `IXX`.
  - Como `H` troca `X ↔ Z`, um erro de fase `Z` troca `|+⟩ ↔ |−⟩` igualzinho a um *bit-flip*!
- **Por que `[[3, 1, 1]]` (distância `d = 1`!) e não `d = 3`?**
  - Porque `ZII` (peso **1**) já é um erro lógico indetectado no *bit-flip*! Ele só tem "distância 3" se o universo só produzir erros `X`.
- **Quando vale a pena? (caixa verde):**
  - Com ruído *bit-flip* puro de taxa `p`, o código falha se ocorrerem 2 ou 3 erros: `p_L = 3p²(1−p) + p³ = 3p² − 2p³`.
  - Para `p` pequeno (ex.: `p = 0,01`), `p_L ≈ 0,0003` — **33× menor!**
  - Fazendo a conta, `p_L < p` sempre que **`p < 1/2` (50%)**.

#### O que mostrar no elemento interativo (*Simulador de Injeção de Erro*)
1. Clique em **`1 erro X (q0)`**: síndrome `10`, feed-forward aplica `X` em `q0`, saída verde **`I_L RECUP.`**. (Note que a linha `10` da tabela à esquerda também acende!)
2. Clique em **`2 erros X (aliasing!)`** (`XXI`): **ponto-chave!** A síndrome dá `01` — *idêntica* à de um erro em `q2` (`IIX`). O decodificador aplica `X` em `q2`, completando `XXX = X_L` → saída vermelha **`X_L ERRO`**! Esse "disfarce" de 2 erros como 1 erro chama-se ***aliasing***.
3. Clique em **`1 erro Z (q0)`** (ainda em *Bit-flip*): síndrome `00` (ninguém apita!), mas a saída dá **`Z_L ERRO`** — passa invisível!
4. Agora mude o botão no topo direito para **`Phase-flip`** (com `ZII` ainda injetado): aparecem as portas **`H`**, a síndrome dispara `10`, aplica `Z` em `q0` e recupera **`I_L RECUP.`**!

#### Transição
> "3 qubits protegem contra `X` *ou* contra `Z`. Se quisermos proteger contra `X`, `Y` e `Z` ao mesmo tempo, qual é o **menor** número possível de qubits?"

---

### Slide 9 — *Limite Quântico de Hamming e o Código Perfeito `[[5, 1, 3]]`*
- **Tempo sugerido:** ~2 min
- **Ideia em 1 frase:** Por pura contagem de espaço, `n = 5` é o menor número absoluto de qubits capaz de corrigir qualquer erro arbitrário de 1 qubit — e cabe na conta **exata** (`32 = 32`).

#### Explicação simples
- **Ideia do limite quântico de Hamming (Eq. 11):** imagine que você precisa guardar vários "pacotes" de 2 dimensões (1 qubit lógico) em um prédio de `2ⁿ` andares sem nenhum pacote encostar no outro:
  - 1 pacote para o estado **sem erro** (`IIIII`).
  - `3n` pacotes para todos os erros de 1 qubit (`X`, `Y` ou `Z` em cada um dos `n` qubits).
  - Total necessário: **`2(1 + 3n) ≤ 2ⁿ`**.
- **Olhe o gráfico de barras à esquerda:**
  - `n = 3`: precisa `20`, tem `8` (não cabe).
  - `n = 4`: precisa `26`, tem `16` (não cabe!).
  - **`n = 5`: precisa `32`, tem `32` (`★` — encaixe EXATO!).**
  - *(Nota: o código histórico de Shor usa `n = 9`, e o de Steane usa `n = 7`; o de Laflamme et al. de 1996 atinge o mínimo absoluto `n = 5`!)*
- **Por que se chama "código perfeito"?** Porque sobra **zero** espaço vazio! As `2⁴ = 16` síndromes de 4 bits correspondem 1-para-1 a `1 (IIIII) + 15 (3×5)` erros.
- **Geradores cíclicos (Eq. 12):** não precisa decorar os 4! Basta memorizar **`S₀ = XZZXI`** e ir empurrando uma letra para a direita (em anel):
  - `S₀ = XZZXI` → `S₁ = IXZZX` → `S₂ = XIXZZ` → `S₃ = ZXIXZ`.
  - O 5º deslocamento (`ZZXIX`) é redundante: é igual ao produto `S₀ S₁ S₂ S₃`.
- **Regra XOR para `Y`:** como `Y = iXZ`, a síndrome de `Y` em um qubit é simplesmente o **XOR** (soma mod 2 bit a bit) das síndromes de `X` e `Z` naquele mesmo qubit!

#### O que mostrar no elemento interativo (*Explorador das 16 Síndromes*)
1. Mostre `XIIII` (`q0`, `X`): no pentágono só `S3` fica vermelho → síndrome **`0001`**.
2. Clique em **`Z`** (mantendo `q0`): síndrome **`1010`** (`S0` e `S2` vermelhos).
3. Clique em **`Y`** (mantendo `q0`): síndrome **`1011`** — e aponte o selo no topo direito: `s(Y₀) = 0001 ⊕ 1010 = 1011`!
4. Clique em qualquer outro qubit (`q1`, `q2`, ...) no próprio pentágono ou na grade de 16 células para mostrar que **todas as 16 síndromes são distintas**.

#### Transição
> "Isso cobre os 16 erros de peso 0 e 1. Mas em um canal real, existem `4⁵ = 1024` combinações de erros de Pauli possíveis! O que acontece com as outras 1008?"

---

### Slide 10 — *Enumerador dos 4⁵ = 1024 Erros de Pauli do `[[5, 1, 3]]`*
- **Tempo sugerido:** ~2 min
- **Ideia em 1 frase:** Varrendo todos os 1024 erros possíveis, vemos o preço da "perfeição" (0% dos erros duplos são salvos) e uma surpresa positiva (alguns erros de peso ≥ 3 são salvos por sorte!).

#### Explicação simples
Em 5 qubits, cada qubit pode sofrer `I`, `X`, `Y` ou `Z` → `4⁵ = 1024` erros no total. No Jupyter Notebook, testamos **todos os 1024** um por um, agrupados pelo **peso `w`** (quantos qubits sofreram erro):
- **`w = 0` (`1` erro) e `w = 1` (`15` erros):** **100%** viram `I_L` (recuperados perfeitamente!).
- **`w = 2` (`90` erros):** **ZERO** recuperados! Por quê? Porque o código é **perfeito** — todas as 16 síndromes já estavam ocupadas por `w ≤ 1`, então *todo* erro duplo cai em cima da síndrome de algum erro simples e sofre *aliasing*!
  - Isso explica o termo `−10p²` da equação: existem `C(5,2) = 10` pares de qubits que podem errar ao mesmo tempo.
- **`w = 3, 4, 5` (a surpresa!):** `60`, `135` e `45` erros acabam virando `I_L`! Quando o decodificador aplica a recuperação `R_s`, o produto `R_s · E` coincide por acaso com um **estabilizador** (que age como identidade no código!).
  - Já para erro `X` puro (ou `Z` puro), veja as duas últimas colunas: `0` recuperados para `w ≥ 2`!
- **Simetria perfeita `X_L = Y_L = Z_L`:** em *todas* as linhas (`30, 30, 30`, `70, 70, 70`, `90, 90, 90`, `66, 66, 66`), os três erros lógicos aparecem na **mesma quantidade**. E no total: `256` de cada (`256 × 4 = 1024`)! Isso significa que o canal lógico efetivo é um **canal despolarizante exato**.

#### O que mostrar no elemento interativo (*Fração Recuperada por Peso `w`*)
- No gráfico de barras empilhadas, o verde (`I_L`) é `100%` em `w=0, 1`, cai para **`0%`** em `w=2`, e volta a subir para `22%`, `33%` e `19%` em `w=3, 4, 5`!
- Em `p = 0,080` (inicial): `P_I (despol.) = 0,9467`, `P_I (X puro) = 0,9456`, **`Bônus w ≥ 3 = +0,0010`**.
1. Arraste o *slider* **`p`** para ~`0,14` ou `0,20`: mostre o `Bônus w ≥ 3` crescendo e as massas `P=...` embaixo das barras se deslocando para pesos maiores.
2. Conecte com a legenda: é exatamente esse bônus de `w ≥ 3` que faz o limiar no canal despolarizante (**13,76%**) ser ligeiramente maior que no *bit-flip* puro (**13,11%**)!

#### Transição
> "Agora já entendemos *o que* medir (os estabilizadores). Mas *como* o hardware mede `S_k` sem destruir a superposição `(α, β)`? É aqui que entra o circuito de *phase kickback*."

---

### Slide 11 — *Extração Não Destrutiva de Síndrome & Phase Kickback*
- **Tempo sugerido:** ~2 min 30 s
- **Ideia em 1 frase:** Usando um qubit auxiliar (*ancilla*) e duas portas Hadamard, o sinal `±1` do estabilizador "pula" para a *ancilla* — permitindo ler o erro sem tocar nos dados.

#### Explicação simples
O circuito tem 4 passos muito limpos (é o famoso *teste de Hadamard*):
- **Linha de cima (`|ψ_err⟩`):** os `n` qubits de dados.
- **Linha de baixo (`|0⟩_a`):** 1 qubit auxiliar (*ancilla*) limpo.
- **O truque do *phase kickback* ("retrocesso de fase"):** quando fazemos uma porta controlada `Λ(S_k)` com a *ancilla* em `|+⟩ = (|0⟩+|1⟩)/√2`:
  - Se `|ψ_err⟩` tem autovalor **`+1`** (sem erro), nada muda: a *ancilla* fica em **`|+⟩`**.
  - Se `|ψ_err⟩` tem autovalor **`−1`** (erro anticomutante), o sinal `−1` nasce no registrador de dados, **mas em produto tensorial um escalar pode escorregar para o outro fator**: `(−|ψ_err⟩)|1⟩ = |ψ_err⟩(−|1⟩)`! Assim a *ancilla* vira **`|−⟩`** e os dados saem **intactos e desemaranhados**!
- **Os 3 cartões de baixo:**
  1. **Projetores (Eq. 13):** `Π_± = (I ± S_k)/2` separam o espaço em "passou (`+1`)" e "falhou (`−1`)". `E|0_L⟩` e `E|1_L⟩` têm o *mesmo* autovalor (Eq. 14).
  2. **Estado fatorado (Eq. 15):** antes da medição, dados e *ancillas* estão **separados** (`⊗`). Medir uma parte desemaranhada **jamais** perturba a outra!
  3. **Feed-forward & tolerância a falhas:** um decodificador clássico lê `s` e decide `R_s` (em hardware moderno, muitas vezes nem aplica a porta física — só atualiza o ***Pauli frame*** em software!). E se a *própria ancilla* errar? Usam-se ***flag qubits*** ou esquemas de Shor/Steane.

#### O que mostrar no elemento interativo (*Stepper de Circuito*)
1. Mude a aba no topo para **`Autoestado λ = −1 (s = 1)`** (é o caso mais didático!).
2. Vá clicando em **`Próximo passo ▶`** de `0 → 1 → 2 → 3 → 4`, acompanhando a **bússola da ancilla** à direita:
   - `0`: seta para cima (`|0⟩`).
   - `1` (`Hₐ`): gira para a direita (`|+⟩`).
   - `2` (`Λ(Sₖ)`): **pare aqui!** Aponte o aviso vermelho **`← fase −1!`** e a seta pulando para a esquerda (`|−⟩`)!
   - `3` (`Hₐ`): gira para baixo (`|1⟩`).
   - `4` (Medição): lê **`s_k = 1`** com 100% de certeza, e os dados mantêm `α|0_L⟩ + β|1_L⟩`!
3. *(Bônus rápido)* Clique na aba **`Erro contínuo U(θ, x̂)`** na etapa `4`: mostre que a medição fecha a conexão com o Slide 5 (projeta em `|ψ_L⟩` com prob. `cos²` ou em `X₀|ψ_L⟩` com prob. `sin²`).

#### Transição
> "Com o circuito completo na mão, rodamos simulações estocásticas (Monte Carlo) de 3000 repetições no Notebook para ver o estado recuperado na esfera de Bloch."

---

### Slide 12 — *Ciclo Completo de QEC e Tomografia na Esfera de Bloch*
- **Tempo sugerido:** ~2 min
- **Ideia em 1 frase:** O ruído "encolhe" o vetor de Bloch rumo ao centro; a correção de erros puxa o vetor de volta para perto da superfície — preservando fidelidade e coerência.

#### Explicação simples
- **Fluxo no topo (4 caixinhas):** Codifica → sorteia ruído físico `p` em cada qubit → extrai síndrome via *phase kickback* → aplica correção `R_s`, decodifica e tira a média sobre `N = 3000 shots` para reconstruir `ρ_out` (*tomografia*).
- **Vetor de Bloch `r⃗ = (r_x, r_y, r_z)`:**
  - Estado puro ideal fica na **casca** da esfera (`‖r⃗‖ = 1`).
  - Ruído mistura o estado e **encolhe** a seta para dentro (`‖r⃗‖ < 1`). No centro (`r⃗ = 0`), temos `ρ = I/2` (ruído puro, 0% de informação).
- **Tabela de resultados exatos (estado de teste `θ = 1,15`, `φ = 0,85`):**
  - *Bit-flip* (`p = 0,15`): fidelidade sobe de **`0,9034`** (sem proteção) para **`0,9633`** (3q)! Coerência `|ρ₀₁|` sobe de `0,3844` para `0,4275`.
  - *Despolarizante* (`p = 0,08`): fidelidade sobe de **`0,9457`** (sem proteção) para **`0,9634`** (`[[5,1,3]]`)!
- **Detalhe geométrico legal (caixa amarela):** repare que sob *bit-flip*, **`r_x = +0,602` NÃO MUDA** (nem no Raw, nem no 3q!). Por quê? Porque o erro `X` gira em torno do eixo `x` — pontos no eixo `x` ficam parados (`X` comuta com `X`), enquanto `y` e `z` encolhem pelo fator `1 − 2p`! Já no despolarizante, `x`, `y` e `z` encolhem **igualmente** (contração isotrópica).

#### O que mostrar no elemento interativo (*Tomografia 3D*)
1. Em **`Bit-flip (3q)`** (`p = 0,15`, dados reais do Notebook): aponte na esfera que a seta **azul** (`Bit-flip 3q`) está bem mais perto da **preta** (`Ideal`) do que a **vermelha** (`Raw`) — e todas têm o mesmo `r_x`! Nas barras à direita, mostre `F = 0,9633`.
2. Arraste o *slider* **`p`** para `0,30` (entra no modo analítico): veja o vetor vermelho encolhendo muito mais rápido que o azul.
3. Clique na aba **`Despolarizante (5q)`** (`p = 0,08`): agora as três setas estão perfeitamente **alinhadas na mesma direção** (contração isotrópica), e a seta **verde** (`[[5,1,3]]`) vence a vermelha (`Raw`).
4. *(Opcional)* Se arrastar `p` acima de `0,14` no modo despolarizante, a seta verde fica **menor** que a vermelha — gancho perfeito para o Slide 13!

#### Transição
> "Acabamos de ver que para `p` muito alto o código de 5 qubits pode até ficar *pior* que não fazer nada. Vamos mapear exatamente onde fica esse ponto de virada `p*`!"

---

### Slide 13 — *Limiar de Ganho (`p*`) e Supressão Quadrática de Erro*
- **Tempo sugerido:** ~2 min 30 s
- **Ideia em 1 frase:** Abaixo do ponto de *break-even* `p*`, QECC vence o qubit sem proteção — e, quanto menor o `p`, maior a vantagem porque o erro cai como `p²` em vez de `p`.

#### Explicação simples
- **Por que usamos o estado de teste `|+i⟩`?** Porque ele fica no eixo `y` (`r⃗ = (0, 1, 0)`), sofrendo **igualmente** com erros `X` e `Z`. Se testássemos `|0⟩`, um erro `Z` nem apareceria (falso positivo!).
- **Consistência de métricas (muito importante!):**
  - **Fidelidade de emaranhamento `F_e`:** é a chance `P_I(p)` de não ocorrer *nenhum* erro lógico. Compara-se com `1 − p`.
  - **Fidelidade de estado `F_state` (no canal despolarizante):** quando ocorre um erro `X`, `Y` ou `Z` igualmente (`p/3` cada), **1/3 dos erros deixa o estado de teste intacto** (para `|+i⟩`, o erro `Y` não muda `|+i⟩`!). Por isso o qubit sem proteção tem fidelidade **`1 − (2/3)p`**, e o protegido tem **`1 − (2/3)(1 − P_I)`**. *Nunca compare `F_state` com `1 − p`!*
  - O bom é que o fator `2/3` **cancela** quando igualamos as curvas — o ponto de cruzamento **`p*` é exatamente o mesmo** nas duas métricas!
- **Os 4 números da tabela (`p*` via `brentq`):**
  - 3q *bit/phase-flip* (ruído casado): **`p* = 0,5000`** (ganha em todo `(0; 0,5)`!).
  - 3q *bit-flip* no canal despolarizante: **nenhum `p*`** (perde sempre, porque viola Knill–Laflamme para `Z`!).
  - `[[5,1,3]]` no canal despolarizante: **`p* = 0,1376`** (~13,8%).
  - `[[5,1,3]]` em *bit/phase* puro: **`p* = 0,1311`** (~13,1%).
- **Pontos com barras de erro:** simulações Monte Carlo reais (`N = 1500` shots/ponto, IC 95%), batendo em cima das curvas teóricas (desvio máximo ~`0,02`).
- **Gráfico log-log:** se o erro é `1 − F ≈ c · p^α`, em escala log-log vira uma reta de **inclinação `α`**:
  - Sem código: inclinação **`α = 1`** (`∝ p`).
  - Corrige 1 erro (`t = 1`): inclinação **`α = 2`** (`∝ p²`). Exemplo mental: se você reduz o erro físico em `10×`, o erro lógico cai **`100×`**!

#### O que mostrar no elemento interativo (3 abas!)
1. **`(a) 3 Qubits`:** mostre a área sombreada azul (ganho de `0` até `0,5`) e os pontos verdes (*phase-flip*) e azuis (*bit-flip*) em cima da mesma curva `1 − 3p² + 2p³`. Em `p = 0,080`, `ΔF = +0,0618`.
2. **`(b) Despolarizante`:**
   - Aponte a curva **vermelha** (`Bit-flip 3q`): está **sempre abaixo** da linha tracejada preta (`1 − ⅔p`)! Usar o código errado **piora** o qubit.
   - Aponte a curva **verde** (`[[5,1,3]]`) e o ponto **`p* ≈ 0,1376`**: à esquerda é ganho (`+0,0178` em `p = 0,080`), à direita é perda (porque ter 5 qubits gera mais oportunidades de erro duplo).
3. **`(c) Log-Log (1−F)`:** aponte visualmente a diferença de inclinação (`1` vs `2`). Arraste o *slider* `p` para bem pequeno (ex.: `0,010`) e leia o cartão **`Fator supressão 5q`** lá embaixo (cerca de `10×` em `p = 0,01` e `100×` em `p = 0,001`!).

#### Armadilha comum
- **Não confunda `p*` com `p_th`!**
  - `p*` (*break-even*) é o cruzamento de **um único código** de tamanho fixo (ex.: `[[5,1,3]]` tem `p* = 13,76%` sob circuito perfeito).
  - `p_th` (*threshold*) é o limiar assintótico de uma **família inteira** de códigos crescentes (e em hardware real inclui ruído nas próprias portas e medições, ficando em torno de `0,5%–1%`).

#### Transição
> "Com um código fixo de `d = 3`, já conseguimos supressão quadrática (`p²`). Mas e se quisermos erro de `10⁻¹²` para rodar algoritmos grandes? Aí entra o Teorema do Limiar e os avanços experimentais recentes!"

---

### Slide 14 — *Desenvolvimentos Recentes em Correção de Erros*
- **Tempo sugerido:** ~2 min 30 s – 3 min
- **Ideia em 1 frase:** A teoria de QECC já saiu do papel: entre 2024 e 2025, quatro grandes plataformas demonstraram supressão exponencial de erros, dezenas de qubits lógicos, códigos compactos e proteção no próprio hardware.

#### Explicação simples
- **Teorema do Limiar (caixa azul no topo):** garante que, se o ruído físico ficar abaixo de uma taxa crítica `p_th` (com erros suficientemente locais), podemos baixar o erro lógico para **qualquer** valor desejado só aumentando o tamanho do código — e o custo de qubits cresce de forma razoável (*polilogarítmica*, não exponencial!).
- **Os 4 pilares (cartões clicáveis):**
  1. **Google Willow (*Surface Codes*, Nature 2025):** grade 2D de 105 qubits supercondutores. Ao aumentar a distância (`d = 3 → 5 → 7`), o erro lógico cai por um fator **`Λ = 2,14`** a cada passo (menos da metade!). Em `d = 7`, o qubit lógico atingiu `0,143%` por ciclo — **2,4× melhor** que o melhor qubit físico do chip! E em `d = 5`, rodaram decodificação em tempo real por **1 milhão de ciclos**.
  2. **Átomos Neutros (Bluvstein et al., Nature 2024):** em vez de fios fixos em um chip, movem 280 átomos de rubídio (`⁸⁷Rb`) com *pinças ópticas* (lasers!). Rodaram até **48 qubits lógicos** em blocos `[[8, 3, 2]]` com portas transversais (que não espalham erros dentro do bloco).
     - *Nuance importante:* como **`d = 2`**, `t = ⌊(2−1)/2⌋ = 0` → `[[8,3,2]]` faz **detecção** de 1 erro, não correção ativa completa! (Mostrar que o grupo percebeu isso impressiona muito a banca.)
  3. **qLDPC — IBM (Bravyi et al., Nature 2024):** códigos 2D locais sofrem do limite geométrico `k d² = O(n)` (dobrar a distância exige 4× mais qubits). Relaxando a localidade com algumas conexões de longo alcance, o *Gross code* `[[144, 12, 12]]` (288 qubits com ancillas) guarda **12 qubits lógicos** com distância 12 usando **~10× menos qubits** que *surface codes* equivalentes!
  4. **Cat Qubits Bosônicos (Réglade 2024; Putterman 2025):** guardam `|0_L⟩` e `|1_L⟩` como estados coerentes de fases opostas (`|α⟩` e `|−α⟩`) em uma cavidade de micro-ondas. Aumentando o número de fótons `|α|²`, o erro de ***bit-flip* cai exponencialmente** (`e^(−2|α|²)`), chegando a **> 10 segundos** de vida! Aí só sobra corrigir ***phase-flip*** — usando um código de repetição externo, exatamente a ideia do **Slide 8**! *(Belo fechamento de arco!)*

#### O que mostrar no elemento interativo (clique nos 4 cartões!)
1. **`Google Willow`:** comece em `Λ = 2,14` (barras caindo de `0,65%` em `d=3` até `0,01%` em `d=13`, com `d=7` verde em `0,143%`). **Arraste `Λ` para `< 1,0` (ex.: `0,80`)**: todas as barras ficam **vermelhas e crescem** — mostra visualmente que *acima do limiar, adicionar mais qubits PIORA tudo!* Volte para `2,14`.
2. **`Bluvstein et al.`:** aponte no gráfico a comparação entre `d = 2` (`t = 0`, detecção) e `d = 3, 7, 12` (`t = 1, 3, 5`, correção).
3. **`Bravyi et al. (IBM)`:** compare visualmente a barrinha verde (`288 qubits`) com a barra laranja (`~2880 qubits` em *surface codes*).
4. **`Cat Qubits`:** arraste o *slider* **`|α|²`** (padrão `4,0` → `3,35e-4`) até `8,0` para mostrar a reta despencando em escala logarítmica.

#### Transição
> "Com isso, fechamos o arco desde a álgebra linear básica das matrizes de Pauli até os chips quânticos atuais. Deixamos aqui nossas referências e abrimos para perguntas!"

---

### Slide 15 — *Referências Bibliográficas*
- **Tempo sugerido:** ~20 s + Q&A
- **Ideia em 1 frase:** Encerrar de forma limpa, agradecer a atenção e disponibilizar as 16 referências (1–10: fundamentos e teoria; 11–16: avanços experimentais e arquiteturais 2010–2025).

#### Dica para o encerramento e Q&A
- Agradeça e diga explicitamente que os slides têm simuladores interativos — se alguém perguntar algo, aperte **`G`** para abrir a grade e pular direto ao slide relevante!
- Todos os links `doi:` e `arXiv:` são clicáveis se alguém quiser conferir depois.

---

## 5. Mini-glossário de bolso (em bom português)

| Termo | Significado simples |
|---|---|
| **Superposição** | Estado `α|0⟩ + β|1⟩` que combina `|0⟩` e `|1⟩` com amplitudes complexas. |
| **Fase relativa (`φ`)** | Diferença de ângulo complexo entre `α` e `β`; invisível na probabilidade direta de `0`/`1`, mas essencial para interferência. |
| **Coerência (`|ρ₀₁|`)** | Tamanho dos termos fora da diagonal da matriz densidade; mede "o quanto o estado ainda é quântico". |
| **Operador unitário (`U†U = I`)** | Evolução quântica reversível que preserva comprimentos e ângulos (produtos internos). |
| **Hermitiano (`P† = P`)** | Matriz igual à própria transposta conjugada; representa grandezas mensuráveis (autovalores reais). |
| **Involução (`P² = I`)** | Operador que é o próprio inverso — aplicar de novo desfaz o efeito. |
| **Comutar / Anticomutar** | `AB = BA` (ordem não importa) vs. `AB = −BA` (trocar a ordem inverte o sinal). |
| **Canal CPTP** | Modelo matemático mais geral de ruído quântico físico (preserva positividade e traço = 1). |
| **Estabilizador (`S_k`)** | Teste de paridade de Pauli que retorna `+1` para todo estado válido do código. |
| **Síndrome (`s`)** | Sequência de bits (`0` = `+1`, `1` = `−1`) que identifica o erro *sem* revelar `(α, β)`. |
| **Ancilla** | Qubit auxiliar usado para ler a síndrome e proteger os qubits de dados do colapso. |
| ***Phase kickback*** | Truque em que o sinal `±1` do alvo (dados) passa para a fase do controle (*ancilla*). |
| ***Aliasing*** | Quando um erro grande (ex.: peso 2) produz a mesma síndrome de um erro pequeno (peso 1), enganando o decodificador. |
| ***Feed-forward*** | Usar o bit clássico medido na *ancilla* para decidir qual correção aplicar nos dados. |
| ***Pauli frame*** | Em vez de aplicar `X`/`Z` fisicamente, anotar o erro em software e corrigir a interpretação no final. |
| ***Break-even* (`p*`) vs. *Threshold* (`p_th`)** | `p*` = ponto em que 1 código fixo vence o qubit cru. `p_th` = limiar abaixo do qual aumentar o tamanho do código suprime o erro exponencialmente. |
| **Peso (`w`)** | Quantidade de posições diferentes de `I` em uma cadeia de Pauli (ex.: `XZZXI` tem peso 4). |

---

## 6. Perguntas prováveis da plateia (e qual slide abrir!)

1. **"Na prática, as portas de codificação e as *ancillas* também não têm erro?"**
   - *Resposta:* Sim! Na nossa simulação didática (Slides 12–13), o modelo é *code-capacity* (só os qubits de dados sofrem ruído, portas e medições são ideais), por isso `p*` dá alto (~`13,8%` no `[[5,1,3]]`). Em hardware real (*circuit-level noise*), portas e *ancillas* também erram — por isso se usam **circuitos tolerantes a falhas** (*flag qubits*, esquemas de Shor/Steane) e o *threshold* `p_th` cai para `~0,5%–1%` (Slide 14).
   - *Slide para abrir:* **Slide 11** ou **Slide 14**.

2. **"Se o código `[[5,1,3]]` é 'perfeito', por que o Google Willow usa *Surface Code* em vez dele?"**
   - *Resposta:* "Perfeito" significa apenas que satura o limite de Hamming para `t = 1` (corrige 1 erro). Mas o `[[5,1,3]]` tem distância fixa `d = 3`, exige conectividade em anel/peso 4 não trivial em grade 2D plana e não escala facilmente sem concatenação. O *surface code* usa só vizinhos próximos em 2D, tem *threshold* alto (`~1%`) e permite aumentar `d = 3, 5, 7, ...` continuamente.
   - *Slide para abrir:* **Slide 9** e **Slide 14**.

3. **"Por que o *threshold* do `[[5,1,3]]` é menor que o de 3 qubits (`13,8%` vs `50%`)?"**
   - *Resposta:* Dois motivos: (1) o código de 3 qubits está em um cenário *fácil* (ruído só de `X` ou só de `Z`); no canal despolarizante ele **nunca** ganha (`p*` não existe!). (2) O `[[5,1,3]]` tem mais qubits físicos (`5` contra `3`), então existem `C(5,2) = 10` pares de qubits onde um erro duplo pode acontecer, contra só `C(3,2) = 3` pares no de 3 qubits.
   - *Slide para abrir:* **Slide 13 (aba b)** e **Slide 10**.

4. **"Por que `[[5,1,3]]` vai ligeiramente *melhor* no despolarizante (`13,76%`) do que no *bit-flip* puro (`13,11%`)?"**
   - *Resposta:* Porque, na tabela dos 1024 erros, há `60 + 135 + 45 = 240` erros mistos de peso `w ≥ 3` que após a recuperação caem em um estabilizador (`I_L`), dando um pequeno bônus. Já para erros `X` puros, **nenhum** erro de peso `≥ 2` é recuperado.
   - *Slide para abrir:* **Slide 10**.

5. **"A discretização funciona mesmo se o erro for uma rotação minúscula, tipo `θ = 0,001 rad`?"**
   - *Resposta:* Sim! Nesse caso `cos²(θ/2) ≈ 0,99999975` — em 99,999975% das vezes a medição da síndrome dá `0000` e **projeta o estado de volta para `|ψ_L⟩` exato**, apagando a rotação minúscula! Nos raros `0,000025%`, ela vira um erro de Pauli discreto completo que a recuperação corrige com `F = 1`.
   - *Slide para abrir:* **Slide 5** (mova `θ` perto de `0,05` para mostrar!).

6. **"Por que vocês disseram que no experimento de Bluvstein (`[[8,3,2]]`) não há correção completa?"**
   - *Resposta:* Pela fórmula `t = ⌊(d−1)/2⌋`, com distância `d = 2` temos `t = 0`. Um erro de peso 1 dispara a síndrome (sabemos que *houve* erro e podemos descartar/pós-selecionar), mas dois erros diferentes compartilham a mesma síndrome — então não dá para identificar unicamente qual corrigir.
   - *Slide para abrir:* **Slide 14 (cartão Bluvstein)** e **Slide 7**.

7. **"Por que `r_x` não muda no código *bit-flip* na tomografia?"**
   - *Resposta:* Porque o ruído é `X`, e `X` **comuta** com `X` (`X·X·X = X`), mantendo `r_x = Tr(ρX)` constante. Já com `Y` e `Z`, `X` **anticomuta** (`X·Z·X = −Z`), encolhendo `r_y` e `r_z` por `1 − 2p`.
   - *Slide para abrir:* **Slide 12**.
