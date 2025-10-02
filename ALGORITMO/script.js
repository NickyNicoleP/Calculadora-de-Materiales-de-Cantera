// --- EVENT LISTENERS ---
document.getElementById('solveInverseBtn').addEventListener('click', () => solveSystem('inverse'));
document.getElementById('solveSeidelBtn').addEventListener('click', () => solveSystem('seidel'));
document.getElementById('solveJacobiBtn').addEventListener('click', () => solveSystem('jacobi'));
document.getElementById('solveLUBtn').addEventListener('click', () => solveSystem('lu'));

// --- MAIN SOLVER FUNCTION ---
function solveSystem(method) {
    const { A, B, originalA } = getInputs();
    let solution = null;
    let iterations = 0;
    let methodName = "";

    try {
        switch (method) {
            case 'inverse':
                solution = solveByInverse(A, B);
                methodName = "Matriz Inversa";
                break;
            case 'seidel':
                const seidelResult = solveByGaussSeidel(A, B);
                solution = seidelResult.solution;
                iterations = seidelResult.iterations;
                methodName = `Gauss-Seidel (${iterations} iteraciones)`;
                break;
            case 'jacobi':
                const jacobiResult = solveByJacobi(A, B);
                solution = jacobiResult.solution;
                iterations = jacobiResult.iterations;
                methodName = `Jacobi (${iterations} iteraciones)`;
                break;
            case 'lu':
                solution = solveByLU(A, B);
                methodName = "Descomposición LU";
                break;
        }
        displayResults(solution, methodName);
        drawPlot(originalA, B, solution);
    } catch (error) {
        alert(error.message);
    }
}

// --- HELPER FUNCTIONS ---
function getInputs() {
    // Matriz A (en decimales)
    const A = [
        [parseFloat(document.getElementById('a11').value) / 100, parseFloat(document.getElementById('a12').value) / 100, parseFloat(document.getElementById('a13').value) / 100],
        [parseFloat(document.getElementById('a21').value) / 100, parseFloat(document.getElementById('a22').value) / 100, parseFloat(document.getElementById('a23').value) / 100],
        [parseFloat(document.getElementById('a31').value) / 100, parseFloat(document.getElementById('a32').value) / 100, parseFloat(document.getElementById('a33').value) / 100]
    ];
    // Matriz original para el gráfico (en porcentajes)
    const originalA = [
        [parseFloat(document.getElementById('a11').value), parseFloat(document.getElementById('a12').value), parseFloat(document.getElementById('a13').value)],
        [parseFloat(document.getElementById('a21').value), parseFloat(document.getElementById('a22').value), parseFloat(document.getElementById('a23').value)],
        [parseFloat(document.getElementById('a31').value), parseFloat(document.getElementById('a32').value), parseFloat(document.getElementById('a33').value)]
    ];
    // Vector B
    const B = [
        parseFloat(document.getElementById('b1').value),
        parseFloat(document.getElementById('b2').value),
        parseFloat(document.getElementById('b3').value)
    ];
    return { A, B, originalA };
}

function displayResults(solution, methodName) {
    document.getElementById('result-method').innerHTML = `<b>Método:</b> ${methodName}`;
    document.getElementById('result-x1').innerHTML = `<b>Cantera 1 (x₁):</b> ${solution[0].toFixed(2)} m³`;
    document.getElementById('result-x2').innerHTML = `<b>Cantera 2 (x₂):</b> ${solution[1].toFixed(2)} m³`;
    document.getElementById('result-x3').innerHTML = `<b>Cantera 3 (x₃):</b> ${solution[2].toFixed(2)} m³`;
}

// --- SOLVER ALGORITHMS ---

function solveByInverse(A, B) {
    const det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
                A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    if (Math.abs(det) < 1e-10) throw new Error("El sistema no tiene solución única (determinante es cero).");

    const invDet = 1 / det;
    const invA = [
        [(A[1][1]*A[2][2] - A[2][1]*A[1][2])*invDet, (A[0][2]*A[2][1] - A[0][1]*A[2][2])*invDet, (A[0][1]*A[1][2] - A[0][2]*A[1][1])*invDet],
        [(A[1][2]*A[2][0] - A[1][0]*A[2][2])*invDet, (A[0][0]*A[2][2] - A[0][2]*A[2][0])*invDet, (A[1][0]*A[0][2] - A[0][0]*A[1][2])*invDet],
        [(A[1][0]*A[2][1] - A[2][0]*A[1][1])*invDet, (A[2][0]*A[0][1] - A[0][0]*A[2][1])*invDet, (A[0][0]*A[1][1] - A[1][0]*A[0][1])*invDet]
    ];

    return [
        invA[0][0] * B[0] + invA[0][1] * B[1] + invA[0][2] * B[2],
        invA[1][0] * B[0] + invA[1][1] * B[1] + invA[1][2] * B[2],
        invA[2][0] * B[0] + invA[2][1] * B[1] + invA[2][2] * B[2]
    ];
}

function solveByGaussSeidel(A, B, maxIter = 100, tolerance = 1e-7) {
    let x = [0, 0, 0];
    for (let k = 0; k < maxIter; k++) {
        let x_old = [...x];
        for (let i = 0; i < 3; i++) {
            let sigma = 0;
            for (let j = 0; j < 3; j++) {
                if (i !== j) {
                    sigma += A[i][j] * x[j];
                }
            }
            x[i] = (B[i] - sigma) / A[i][i];
        }
        let error = Math.sqrt(x.reduce((sum, val, i) => sum + (val - x_old[i])**2, 0));
        if (error < tolerance) return { solution: x, iterations: k + 1 };
    }
    throw new Error("Gauss-Seidel no convergió después de " + maxIter + " iteraciones.");
}

function solveByJacobi(A, B, maxIter = 500, tolerance = 1e-7) {
    let x = [0, 0, 0];
    let x_new = [...x];
    for (let k = 0; k < maxIter; k++) {
        for (let i = 0; i < 3; i++) {
            let sigma = 0;
            for (let j = 0; j < 3; j++) {
                if (i !== j) {
                    sigma += A[i][j] * x[j];
                }
            }
            x_new[i] = (B[i] - sigma) / A[i][i];
        }
        let error = Math.sqrt(x_new.reduce((sum, val, i) => sum + (val - x[i])**2, 0));
        x = [...x_new];
        if (error < tolerance) return { solution: x, iterations: k + 1 };
    }
    throw new Error("Jacobi no convergió después de " + maxIter + " iteraciones.");
}

function solveByLU(A, B) {
    const n = A.length;
    let L = Array(n).fill(0).map(() => Array(n).fill(0));
    let U = Array(n).fill(0).map(() => Array(n).fill(0));

    for (let i = 0; i < n; i++) {
        L[i][i] = 1;
        for (let k = i; k < n; k++) {
            let sum = 0;
            for (let j = 0; j < i; j++) sum += (L[i][j] * U[j][k]);
            U[i][k] = A[i][k] - sum;
        }
        for (let k = i + 1; k < n; k++) {
            let sum = 0;
            for (let j = 0; j < i; j++) sum += (L[k][j] * U[j][i]);
            L[k][i] = (A[k][i] - sum) / U[i][i];
        }
    }

    let y = new Array(n).fill(0);
    for (let i = 0; i < n; i++) {
        let sum = 0;
        for (let j = 0; j < i; j++) sum += L[i][j] * y[j];
        y[i] = (B[i] - sum) / L[i][i];
    }
    
    let x = new Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) {
        let sum = 0;
        for (let j = i + 1; j < n; j++) sum += U[i][j] * x[j];
        x[i] = (y[i] - sum) / U[i][i];
    }
    return x;
}


// --- 3D PLOTTING FUNCTION ---
function drawPlot(A, B, solution) {
    const traces = [];
    const colors = ['#1f77b4', '#ff7f0e', '#2ca02c']; // blue, orange, green

    // Generar datos para cada plano
    for (let i = 0; i < 3; i++) {
        const eq = { a: A[i][0], b: A[i][1], c: A[i][2], d: B[i] };
        
        // Crear una malla de puntos para el plano
        const x_vals = [-1000, 12000];
        const y_vals = [-1000, 12000];
        let z_vals = [[], []];

        for (let row = 0; row < 2; row++) {
            for (let col = 0; col < 2; col++) {
                // Ecuación del plano: ax + by + cz = d  =>  z = (d - ax - by) / c
                z_vals[row][col] = (eq.d - eq.a * x_vals[row] - eq.b * y_vals[col]) / eq.c;
            }
        }

        traces.push({
            x: x_vals,
            y: y_vals,
            z: z_vals,
            type: 'surface',
            name: `Ecuación ${i + 1}`,
            colorscale: [[0, colors[i]], [1, colors[i]]],
            opacity: 0.6,
            showscale: false
        });
    }

    // Añadir el punto de la solución
    traces.push({
        x: [solution[0]],
        y: [solution[1]],
        z: [solution[2]],
        mode: 'markers',
        type: 'scatter3d',
        name: 'Solución',
        marker: {
            color: '#d62728', // red
            size: 10,
            symbol: 'diamond'
        }
    });

    const layout = {
        title: 'Visualización de Ecuaciones (Planos)',
        scene: {
            xaxis: { title: 'Cantera 1 (m³)' },
            yaxis: { title: 'Cantera 2 (m³)' },
            zaxis: { title: 'Cantera 3 (m³)' }
        },
        margin: { l: 0, r: 0, b: 0, t: 40 }
    };

    Plotly.newPlot('plot', traces, layout);
}

// Carga inicial
window.onload = () => solveSystem('inverse');