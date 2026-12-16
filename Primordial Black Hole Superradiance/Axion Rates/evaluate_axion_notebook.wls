(* Kernel-side bridge. Called by run_axion_rates.py; source notebooks are read only. *)
Begin["AxionRunner`"];
$HistoryLength = 0;
config = Import[Last[$ScriptCommandLine], "RawJSON"];
If[!AssociationQ[config], Print["Could not read the run configuration."]; Exit[1]];
text[expr_] := ToString[expr, InputForm, PageWidth -> Infinity, CharacterEncoding -> "ASCII"];
fail[message_] := (Print["ERROR: ", message]; Export[config["status_file"],
  <|"status" -> "failed", "error" -> message|>, "RawJSON"]; CloseKernels[]; Exit[1]);
invalid[expr_] := !FreeQ[expr, $Failed | $Aborted | Null | Indeterminate | _DirectedInfinity |
  _Integrate | _NIntegrate | _Global`DifferentialPowerAnni | _Global`DifferentialPowerTrans];

start = AbsoluteTime[];
result = Null;
If[KeyExistsQ[config, "cached_expression"],
  Print["Using saved differential power; no notebook is loaded or evaluated."];
  result = Block[{$Context = "Global`", $ContextPath = {"System`", "Global`"}},
    ToExpression[config["cached_expression"], InputForm]],
(* Read notebook cells as held expressions. Cached Output/Print cells and example
   inputs are never evaluated. Preserve only outer definitions and $Assumptions;
   in particular, skip ClearAll["Global`*"], LaunchKernels[], and nested local
   SetDelayed definitions, which remain inside their enclosing function bodies. *)
nb = Quiet[Check[Get[config["notebook"]], $Failed]];
If[nb === $Failed || Head[nb] =!= Notebook, fail["Cannot read the Mathematica notebook."]];
boxes = Cases[nb, Cell[BoxData[b_], "Input" | "Code", ___] :> b, Infinity];
heldCells = Block[{$Context = "Global`", $ContextPath = {"System`", "Global`"}},
  ToExpression[#, StandardForm, HoldComplete] & /@ boxes];
entryPattern = If[config["mode"] === "annihilation",
  HoldPattern[SetDelayed[Global`DifferentialPowerAnni[___], _]],
  HoldPattern[SetDelayed[Global`DifferentialPowerTrans[___], _]]];
selected = Select[heldCells, !FreeQ[#, entryPattern] &];
If[Length[selected] =!= 1, fail["Expected exactly one definitions cell containing the calculation entry point."]];
held = First[selected];
positions = Position[held, HoldPattern[SetDelayed[_, _] | Set[$Assumptions, _]], {0, Infinity}, Heads -> False];
positions = Select[positions, Function[p, !AnyTrue[positions,
  Function[q, Length[q] < Length[p] && Take[p, Length[q]] === q]]]];
definitions = Extract[held, #, HoldComplete] & /@ positions;
If[Length[definitions] < 2, fail["No notebook function definitions were found."]];
If[config["kernels"] == 1,
  definitions = definitions /. {HoldPattern[ParallelMap] -> Map, HoldPattern[DistributeDefinitions[___]] :> Null}];
Scan[ReleaseHold, definitions];
$Assumptions = And @@ Flatten[{$Assumptions, Global`Nocc > 0, Global`Ng > 0, Global`Ne > 0}];
If[config["kernels"] > 1,
  LaunchKernels[config["kernels"]];
  If[$KernelCount == 0, fail["No parallel kernels could be started; try --kernels 1."]];
  DistributeDefinitions["Global`", $Assumptions]];
Print["Loaded ", Length[definitions], " definitions from ", FileNameTake[config["notebook"]]];
Print["Evaluating ", config["mode"], " for ", config["levels"], "; kernels: ", Max[1, $KernelCount]];

If[config["mode"] === "annihilation",
  {n, ell, m} = config["levels"]["level"];
  result = Global`DifferentialPowerAnni[Global`\[Theta]k, Global`\[Phi]k, n, ell, m,
    Global`\[Alpha], Global`rg, Global`Nocc, Global`GN],
  {ne, le, me} = config["levels"]["initial"];
  {ng, lg, mg} = config["levels"]["final"];
  result = Global`DifferentialPowerTrans[Global`\[Theta]k, Global`\[Phi]k,
    ng, lg, mg, ne, le, me, Global`\[Alpha], Global`rg, Global`Ng, Global`Ne, Global`GN]
]
];
If[invalid[result], fail["The notebook returned a failed or unevaluated calculation; see the preceding messages."]];
result = Simplify[result];
record = <|"status" -> "success", "differential_power_inputform" -> text[result]|>;
If[config["mode"] === "transition",
  Print["The transition notebook omits occupation factors; its existing normalization is preserved."]];
parameterSymbols = <|"alpha" -> Global`\[Alpha], "rg" -> Global`rg, "gn" -> Global`GN,
  "occupation" -> Global`Nocc, "theta" -> Global`\[Theta]k, "phi" -> Global`\[Phi]k|>;
parameters = config["parameters"];
If[Length[parameters] > 0,
  rules = KeyValueMap[(parameterSymbols[#1] -> FromDigits[StringReplace[First[#2], "-" -> ""]] *
    If[StringStartsQ[First[#2], "-"], -1, 1]/FromDigits[Last[#2]]) &, parameters];
  substituted = N[result /. rules, 40];
  If[invalid[substituted], fail["Parameter substitution produced an invalid result."]];
  record["substituted_value_inputform"] = text[substituted]];
record["elapsed_seconds"] = N[AbsoluteTime[] - start];
Export[config["status_file"], record, "RawJSON"];
Print["Differential power evaluation complete."];
CloseKernels[];
End[];
Exit[0];
