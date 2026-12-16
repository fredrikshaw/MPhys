(* Leading hydrogenic mass-quadrupole transitions for m = ell > 0.
   Load this file using Get, then try
       N[MassQuadrupoleC[{5,4,4}, {3,2,2}], 10]
       MassQuadrupoleDPdOmega[{5,4,4}, {3,2,2}, theta, alpha, rg, GN]

   Both functions take the initial (higher-energy) state first.
   The power is per N_initial N_final, with hbar = c = 1, rg = G M
   and alpha = mu rg. Multiply by the occupation product once for
   physical power. This is the leading mass quadrupole of arXiv:2612.23131,
   Eq. (A8). For the n44 -> 322 family the paper uses Kerr corrections
   beyond this approximation. See also arXiv:2611.15865, Appendix C.2. *)

BeginPackage["QuadrupoleTransitions`"];

MassQuadrupoleC::usage =
    "MassQuadrupoleC[initial, final] gives the dimensionless coefficient C for two {n,ell,ell} levels with n_initial > n_final.";
MassQuadrupoleDPdOmega::usage =
    "MassQuadrupoleDPdOmega[initial, final, theta, alpha, rg, GN] gives the differential power per occupation product.";

Begin["`Private`"];

validLevelQ[{n_Integer, ell_Integer, m_Integer}] := n > ell > 0 && m == ell;
validLevelQ[_] := False;

(* Normalised hydrogenic radial wavefunction with the exponential removed.
   x = mu alpha r. This equals Exp[x/n] A[n,ell,1,1] R[n,ell,x,1,1]
   in TransitionRateCalculation.nb. *)
radialPolynomial[{n_, ell_, m_}, x_] :=
    2/n^2 Sqrt[(n - ell - 1)!/(n + ell)!] (2 x/n)^ell *
        LaguerreL[n - ell - 1, 2 ell + 1, 2 x/n];

(* Integrate the polynomial times Exp[-beta x] term by term. *)
radialOverlap[e_, g_] := Module[{x, beta, coefficients},
    beta = 1/e[[1]] + 1/g[[1]];
    coefficients = CoefficientList[
        Expand[x^4 radialPolynomial[e, x] radialPolynomial[g, x]], x];
    Sum[coefficients[[j + 1]] j!/beta^(j + 1), {j, 0, Length[coefficients] - 1}]
];

MassQuadrupoleC::levels =
    "Expected two states {n,ell,ell} with n > ell > 0 and n_initial > n_final. Received `1` and `2`.";
MassQuadrupoleC[e_, g_] := Module[{le, lg, dm, k, angular},
    If[!validLevelQ[e] || !validLevelQ[g] || e[[1]] <= g[[1]],
        Message[MassQuadrupoleC::levels, e, g]; Return[$Failed]];
    le = e[[2]]; lg = g[[2]]; dm = e[[3]] - g[[3]];
    If[Abs[le - lg] > 2 || le + lg < 2 || OddQ[le + lg], Return[0]];
    k = (1/g[[1]]^2 - 1/e[[1]]^2)/2;
    angular = (-1)^(g[[3]] + dm) Sqrt[5 (2 le + 1) (2 lg + 1)/(4 Pi)] *
        ThreeJSymbol[{lg, 0}, {le, 0}, {2, 0}] *
        ThreeJSymbol[{lg, -g[[3]]}, {le, e[[3]]}, {2, -dm}];
    16 Pi/75 k^6 (radialOverlap[e, g] angular)^2
];

(* The angular patterns integrate to unity over the sphere. *)
MassQuadrupoleDPdOmega[e_, g_, theta_, alpha_, rg_, gn_] := Module[{coef, pattern},
    coef = MassQuadrupoleC[e, g];
    If[coef === $Failed || coef === 0, Return[coef]];
    pattern = If[e[[3]] == g[[3]],
        15 Sin[theta]^4/(32 Pi),
        5 (1 + 6 Cos[theta]^2 + Cos[theta]^4)/(64 Pi)];
    gn alpha^12/rg^4 coef pattern
];

End[];
EndPackage[];
