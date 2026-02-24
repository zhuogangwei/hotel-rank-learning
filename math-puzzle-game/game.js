// ===== Game State =====
const state = {
    difficulty: null,
    puzzleType: 'solve',
    currentPuzzle: null,
    questionIndex: 0,
    totalQuestions: 10,
    score: 0,
    streak: 0,
    bestStreak: 0,
    correctCount: 0,
    hintUsed: false,
    timerInterval: null,
    elapsedSeconds: 0,
    puzzles: [],
};

// ===== Screens =====
function showScreen(id) {
    document.querySelectorAll('.screen').forEach(s => s.classList.remove('active'));
    document.getElementById(id).classList.add('active');
}

// ===== Difficulty & Type Selection =====
function selectDifficulty(diff) {
    state.difficulty = diff;
    document.querySelectorAll('.difficulty-card').forEach(c => c.classList.remove('selected'));
    document.querySelector(`[data-difficulty="${diff}"]`).classList.add('selected');
}

function selectType(type) {
    state.puzzleType = type;
    document.querySelectorAll('.type-card').forEach(c => c.classList.remove('active'));
    document.querySelector(`[data-type="${type}"]`).classList.add('active');
}

// ===== Start Game =====
function startGame() {
    if (!state.difficulty) {
        // Flash the difficulty selector
        document.querySelector('.difficulty-selector').classList.add('shake');
        setTimeout(() => document.querySelector('.difficulty-selector').classList.remove('shake'), 500);
        return;
    }

    state.questionIndex = 0;
    state.score = 0;
    state.streak = 0;
    state.bestStreak = 0;
    state.correctCount = 0;
    state.elapsedSeconds = 0;

    generateAllPuzzles();
    showScreen('game-screen');
    startTimer();
    loadPuzzle();
}

function startTimer() {
    clearInterval(state.timerInterval);
    state.timerInterval = setInterval(() => {
        state.elapsedSeconds++;
        document.getElementById('timer').textContent = formatTime(state.elapsedSeconds);
    }, 1000);
}

function formatTime(secs) {
    const m = Math.floor(secs / 60);
    const s = secs % 60;
    return `${m}:${s.toString().padStart(2, '0')}`;
}

// ===== Puzzle Generation =====
function randInt(min, max) {
    return Math.floor(Math.random() * (max - min + 1)) + min;
}

function pickOperator(difficulty) {
    if (difficulty === 'easy') return ['+', '-'][randInt(0, 1)];
    if (difficulty === 'medium') return ['+', '-', '*', '/'][randInt(0, 3)];
    return ['+', '-', '*', '/'][randInt(0, 3)];
}

function generateSolvePuzzle(difficulty) {
    if (difficulty === 'easy') {
        const op = pickOperator('easy');
        let a = randInt(1, 20);
        let b = randInt(1, 20);
        if (op === '-' && a < b) [a, b] = [b, a];
        const answer = op === '+' ? a + b : a - b;
        return {
            type: 'solve',
            display: `${a} ${op} ${b} = ?`,
            answer: answer,
            hint: op === '+' ? `Try counting up from ${a}` : `Try counting down from ${a}`,
        };
    }

    if (difficulty === 'medium') {
        const op = pickOperator('medium');
        let a, b, answer;
        if (op === '+') {
            a = randInt(5, 50); b = randInt(5, 50);
            answer = a + b;
        } else if (op === '-') {
            a = randInt(10, 50); b = randInt(1, a);
            answer = a - b;
        } else if (op === '*') {
            a = randInt(2, 12); b = randInt(2, 12);
            answer = a * b;
        } else {
            b = randInt(2, 12); answer = randInt(2, 12);
            a = b * answer;
        }
        return {
            type: 'solve',
            display: `${a} ${op} ${b} = ?`,
            answer: answer,
            hint: op === '*' ? `Think: ${a} groups of ${b}` : `Break it into smaller steps`,
        };
    }

    if (difficulty === 'hard') {
        // Two-step expressions
        const ops = ['+', '-', '*'];
        const op1 = ops[randInt(0, 2)];
        const op2 = ops[randInt(0, 1)]; // just + or - for second
        let a = randInt(2, 20);
        let b = randInt(2, 15);
        let c = randInt(1, 20);

        // Build expression respecting order of operations
        let expression, answer;
        if (op1 === '*') {
            const product = a * b;
            answer = op2 === '+' ? product + c : product - c;
            expression = `${a} * ${b} ${op2} ${c}`;
        } else {
            expression = `${a} ${op1} ${b} ${op2} ${c}`;
            const first = op1 === '+' ? a + b : a - b;
            answer = op2 === '+' ? first + c : first - c;
            // Wrap in parens to clarify
            expression = `(${a} ${op1} ${b}) ${op2} ${c}`;
        }

        return {
            type: 'solve',
            display: `${expression} = ?`,
            answer: answer,
            hint: `Solve what's in the parentheses first!`,
        };
    }

    // Genius
    const variants = randInt(0, 3);
    if (variants === 0) {
        // Exponents
        const base = randInt(2, 9);
        const exp = randInt(2, 3);
        const answer = Math.pow(base, exp);
        return {
            type: 'solve',
            display: `${base}^${exp} = ?`,
            answer: answer,
            hint: `Multiply ${base} by itself ${exp} times`,
        };
    } else if (variants === 1) {
        // Perfect square roots
        const root = randInt(2, 15);
        const square = root * root;
        return {
            type: 'solve',
            display: `sqrt(${square}) = ?`,
            answer: root,
            hint: `What number times itself equals ${square}?`,
        };
    } else if (variants === 2) {
        // Multi-step with multiply
        const a = randInt(2, 12);
        const b = randInt(2, 12);
        const c = randInt(2, 20);
        const answer = a * b + c;
        return {
            type: 'solve',
            display: `${a} * ${b} + ${c} = ?`,
            answer: answer,
            hint: `First calculate ${a} * ${b}, then add ${c}`,
        };
    } else {
        // Modular / remainder
        const a = randInt(10, 99);
        const b = randInt(2, 9);
        const answer = a % b;
        return {
            type: 'solve',
            display: `${a} mod ${b} = ?`,
            answer: answer,
            hint: `Divide ${a} by ${b}. What's the remainder?`,
        };
    }
}

function generateMissingPuzzle(difficulty) {
    if (difficulty === 'easy') {
        const op = pickOperator('easy');
        let a = randInt(1, 15);
        let b = randInt(1, 15);
        if (op === '-' && a < b) [a, b] = [b, a];
        const result = op === '+' ? a + b : a - b;
        // Hide either a or b
        if (randInt(0, 1) === 0) {
            return {
                type: 'missing',
                display: `? ${op} ${b} = ${result}`,
                answer: a,
                hint: `What ${op === '+' ? 'plus' : 'minus'} ${b} equals ${result}?`,
            };
        } else {
            return {
                type: 'missing',
                display: `${a} ${op} ? = ${result}`,
                answer: b,
                hint: `${a} ${op} what equals ${result}?`,
            };
        }
    }

    if (difficulty === 'medium') {
        const ops = ['+', '-', '*'];
        const op = ops[randInt(0, 2)];
        let a, b, result;
        if (op === '+') {
            a = randInt(5, 40); b = randInt(5, 40); result = a + b;
        } else if (op === '-') {
            a = randInt(10, 50); b = randInt(1, a); result = a - b;
        } else {
            a = randInt(2, 12); b = randInt(2, 12); result = a * b;
        }
        if (randInt(0, 1) === 0) {
            return {
                type: 'missing',
                display: `? ${op} ${b} = ${result}`,
                answer: a,
                hint: `Work backwards from ${result}`,
            };
        } else {
            return {
                type: 'missing',
                display: `${a} ${op} ? = ${result}`,
                answer: b,
                hint: `Work backwards from ${result}`,
            };
        }
    }

    if (difficulty === 'hard') {
        // Division missing number
        const b = randInt(2, 12);
        const answer = randInt(2, 12);
        const a = b * answer;
        if (randInt(0, 1) === 0) {
            return {
                type: 'missing',
                display: `? / ${b} = ${answer}`,
                answer: a,
                hint: `Multiply ${b} * ${answer} to find the missing number`,
            };
        } else {
            return {
                type: 'missing',
                display: `${a} / ? = ${answer}`,
                answer: b,
                hint: `Divide ${a} by the answer ${answer} to find the missing number`,
            };
        }
    }

    // Genius - equations
    const a = randInt(2, 15);
    const b = randInt(1, 20);
    const result = a * randInt(2, 5) + b;
    const multiplier = (result - b) / a;
    return {
        type: 'missing',
        display: `${a} * ? + ${b} = ${result}`,
        answer: multiplier,
        hint: `Subtract ${b} from ${result}, then divide by ${a}`,
    };
}

function generateComparePuzzle(difficulty) {
    let leftExpr, rightExpr, leftVal, rightVal;

    if (difficulty === 'easy') {
        leftVal = randInt(1, 20);
        rightVal = randInt(1, 20);
        leftExpr = `${leftVal}`;
        rightExpr = `${rightVal}`;
    } else if (difficulty === 'medium') {
        const a1 = randInt(2, 25); const b1 = randInt(2, 25);
        leftVal = a1 + b1; leftExpr = `${a1} + ${b1}`;
        const a2 = randInt(2, 25); const b2 = randInt(2, 25);
        rightVal = a2 + b2; rightExpr = `${a2} + ${b2}`;
    } else if (difficulty === 'hard') {
        const a1 = randInt(2, 12); const b1 = randInt(2, 12);
        leftVal = a1 * b1; leftExpr = `${a1} * ${b1}`;
        const a2 = randInt(2, 12); const b2 = randInt(2, 12);
        rightVal = a2 * b2; rightExpr = `${a2} * ${b2}`;
    } else {
        // Genius: exponents vs multiplication
        const base = randInt(2, 5); const exp = randInt(2, 3);
        leftVal = Math.pow(base, exp); leftExpr = `${base}^${exp}`;
        const a = randInt(2, 15); const b = randInt(2, 15);
        rightVal = a * b; rightExpr = `${a} * ${b}`;
    }

    let answer;
    if (leftVal > rightVal) answer = '>';
    else if (leftVal < rightVal) answer = '<';
    else answer = '=';

    return {
        type: 'compare',
        display: `${leftExpr}  ___  ${rightExpr}`,
        leftExpr, rightExpr, leftVal, rightVal,
        answer: answer,
        hint: `Calculate each side: left = ${leftVal}, right = ?`,
    };
}

function generatePuzzle(difficulty, type) {
    if (type === 'mixed') {
        const types = ['solve', 'missing', 'compare'];
        type = types[randInt(0, 2)];
    }

    switch (type) {
        case 'solve': return generateSolvePuzzle(difficulty);
        case 'missing': return generateMissingPuzzle(difficulty);
        case 'compare': return generateComparePuzzle(difficulty);
        default: return generateSolvePuzzle(difficulty);
    }
}

function generateAllPuzzles() {
    state.puzzles = [];
    for (let i = 0; i < state.totalQuestions; i++) {
        state.puzzles.push(generatePuzzle(state.difficulty, state.puzzleType));
    }
}

// ===== Load & Display Puzzle =====
function loadPuzzle() {
    if (state.questionIndex >= state.totalQuestions) {
        endGame();
        return;
    }

    state.currentPuzzle = state.puzzles[state.questionIndex];
    state.hintUsed = false;

    // Update header
    document.getElementById('score').textContent = state.score;
    document.getElementById('streak').textContent = state.streak;
    document.getElementById('question-num').textContent =
        `${state.questionIndex + 1}/${state.totalQuestions}`;
    document.getElementById('progress-bar').style.width =
        `${(state.questionIndex / state.totalQuestions) * 100}%`;

    // Hide feedback
    const feedback = document.getElementById('feedback');
    feedback.className = 'feedback hidden';

    // Render puzzle
    const puzzleArea = document.getElementById('puzzle-area');
    const answerArea = document.getElementById('answer-area');
    const puzzle = state.currentPuzzle;

    // Display puzzle question
    let displayHTML = puzzle.display;
    // Stylize special notations
    displayHTML = displayHTML.replace(/sqrt\((\d+)\)/g, '&radic;$1');
    displayHTML = displayHTML.replace(/(\d+)\^(\d+)/g, '$1<sup>$2</sup>');
    displayHTML = displayHTML.replace(/\?/g, '<span class="puzzle-blank">?</span>');
    displayHTML = displayHTML.replace(/___/g, '<span class="puzzle-blank">?</span>');

    puzzleArea.innerHTML = `
        <div class="puzzle-question">${displayHTML}</div>
        <div class="puzzle-instruction">${getInstruction(puzzle.type)}</div>
    `;

    // Render answer area based on type
    if (puzzle.type === 'compare') {
        answerArea.innerHTML = `
            <div class="compare-buttons">
                <button class="compare-btn" onclick="submitCompare('<')">&lt;</button>
                <button class="compare-btn" onclick="submitCompare('=')">=</button>
                <button class="compare-btn" onclick="submitCompare('>')">&gt;</button>
            </div>
        `;
    } else {
        answerArea.innerHTML = `
            <div class="answer-input-row">
                <input type="number" id="answer-input" class="answer-input"
                    placeholder="?" autocomplete="off"
                    onkeydown="if(event.key==='Enter')submitAnswer()">
                <button class="submit-btn" onclick="submitAnswer()">Go!</button>
            </div>
        `;
        // Focus input
        setTimeout(() => {
            const input = document.getElementById('answer-input');
            if (input) input.focus();
        }, 100);
    }

    // Animate in
    puzzleArea.classList.add('bounce');
    setTimeout(() => puzzleArea.classList.remove('bounce'), 300);
}

function getInstruction(type) {
    switch (type) {
        case 'solve': return 'Find the answer!';
        case 'missing': return 'Find the missing number!';
        case 'compare': return 'Which symbol goes in the middle?';
        default: return '';
    }
}

// ===== Submit Answers =====
function submitAnswer() {
    const input = document.getElementById('answer-input');
    if (!input) return;

    const value = input.value.trim();
    if (value === '') return;

    const userAnswer = parseFloat(value);
    checkAnswer(userAnswer);
}

function submitCompare(symbol) {
    // Highlight selected button
    document.querySelectorAll('.compare-btn').forEach(b => {
        b.classList.remove('selected');
        if (b.textContent.trim() === symbol ||
            (symbol === '<' && b.innerHTML.includes('&lt;')) ||
            (symbol === '>' && b.innerHTML.includes('&gt;'))) {
            b.classList.add('selected');
        }
    });

    checkAnswer(symbol);
}

function checkAnswer(userAnswer) {
    const puzzle = state.currentPuzzle;
    const feedback = document.getElementById('feedback');
    const puzzleArea = document.getElementById('puzzle-area');

    const isCorrect = puzzle.type === 'compare'
        ? userAnswer === puzzle.answer
        : parseFloat(userAnswer) === puzzle.answer;

    if (isCorrect) {
        // Correct!
        const streakBonus = state.streak >= 3 ? state.streak * 5 : 0;
        const hintPenalty = state.hintUsed ? 5 : 0;
        const basePoints = getBasePoints();
        const points = Math.max(basePoints - hintPenalty + streakBonus, 5);

        state.score += points;
        state.streak++;
        state.correctCount++;
        if (state.streak > state.bestStreak) state.bestStreak = state.streak;

        let msg = getCorrectMessage();
        if (streakBonus > 0) msg += ` Streak bonus: +${streakBonus}!`;
        feedback.textContent = `${msg} +${points} points`;
        feedback.className = 'feedback correct';

        puzzleArea.classList.add('bounce');
        setTimeout(() => puzzleArea.classList.remove('bounce'), 300);

        // Move to next puzzle
        state.questionIndex++;
        setTimeout(loadPuzzle, 1200);
    } else {
        // Wrong
        state.streak = 0;
        feedback.textContent = `Not quite! Try again.`;
        feedback.className = 'feedback wrong';

        puzzleArea.classList.add('shake');
        setTimeout(() => puzzleArea.classList.remove('shake'), 400);

        // Clear input for retry
        const input = document.getElementById('answer-input');
        if (input) {
            input.value = '';
            input.focus();
        }
    }
}

function getBasePoints() {
    switch (state.difficulty) {
        case 'easy': return 10;
        case 'medium': return 15;
        case 'hard': return 25;
        case 'genius': return 40;
        default: return 10;
    }
}

function getCorrectMessage() {
    const messages = [
        'Correct!', 'Awesome!', 'Nailed it!', 'Brilliant!',
        'You got it!', 'Superb!', 'Well done!', 'Fantastic!',
        'Math wizard!', 'Perfect!'
    ];
    return messages[randInt(0, messages.length - 1)];
}

// ===== Hint =====
function showHint() {
    if (!state.currentPuzzle) return;
    state.hintUsed = true;

    const feedback = document.getElementById('feedback');
    feedback.textContent = `Hint: ${state.currentPuzzle.hint}`;
    feedback.className = 'feedback hint';
}

// ===== Skip =====
function skipPuzzle() {
    const feedback = document.getElementById('feedback');
    feedback.textContent = `Skipped. The answer was ${state.currentPuzzle.answer}`;
    feedback.className = 'feedback wrong';
    state.streak = 0;
    state.questionIndex++;
    setTimeout(loadPuzzle, 1500);
}

// ===== Quit =====
function quitGame() {
    clearInterval(state.timerInterval);
    endGame();
}

// ===== End Game =====
function endGame() {
    clearInterval(state.timerInterval);

    document.getElementById('final-score').textContent = state.score;
    document.getElementById('correct-count').textContent =
        `${state.correctCount}/${state.totalQuestions}`;
    document.getElementById('best-streak').textContent = state.bestStreak;
    document.getElementById('final-time').textContent = formatTime(state.elapsedSeconds);

    // Stars based on performance
    const pct = state.correctCount / state.totalQuestions;
    let starCount = 0;
    if (pct >= 0.2) starCount = 1;
    if (pct >= 0.4) starCount = 2;
    if (pct >= 0.6) starCount = 3;
    if (pct >= 0.8) starCount = 4;
    if (pct >= 1.0) starCount = 5;

    const starsContainer = document.getElementById('stars-container');
    starsContainer.innerHTML = '';
    for (let i = 0; i < 5; i++) {
        const span = document.createElement('span');
        span.className = 'star';
        span.textContent = i < starCount ? '\u2B50' : '\u2606';
        starsContainer.appendChild(span);
    }

    // Title based on performance
    const title = document.getElementById('results-title');
    if (pct >= 1.0) title.textContent = 'PERFECT SCORE!';
    else if (pct >= 0.8) title.textContent = 'Amazing Work!';
    else if (pct >= 0.6) title.textContent = 'Great Job!';
    else if (pct >= 0.4) title.textContent = 'Good Effort!';
    else title.textContent = 'Keep Practicing!';

    document.getElementById('progress-bar').style.width = '100%';

    showScreen('results-screen');

    // Confetti if good score
    if (pct >= 0.6) spawnConfetti();
}

// ===== Confetti =====
function spawnConfetti() {
    const emojis = ['\u2B50', '\u2728', '\u2764\uFE0F', '\uD83C\uDF89', '\uD83C\uDF8A', '\uD83D\uDD25', '\uD83C\uDFC6'];
    for (let i = 0; i < 30; i++) {
        const el = document.createElement('div');
        el.className = 'confetti';
        el.textContent = emojis[randInt(0, emojis.length - 1)];
        el.style.left = `${randInt(0, 100)}vw`;
        el.style.animationDelay = `${Math.random() * 2}s`;
        el.style.animationDuration = `${2 + Math.random() * 2}s`;
        document.body.appendChild(el);
        setTimeout(() => el.remove(), 5000);
    }
}

// ===== Navigation =====
function playAgain() {
    startGame();
}

function goHome() {
    clearInterval(state.timerInterval);
    showScreen('start-screen');
}

// ===== Initialize =====
// Select first difficulty card visual hint
document.addEventListener('DOMContentLoaded', () => {
    // Nothing pre-selected, user must pick
});
