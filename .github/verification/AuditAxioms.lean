open Lean Elab Command in
elab "#audit_axioms " moduleName:ident : command => do
  let env ← getEnv
  let some index := env.getModuleIdx? moduleName.getId
    | throwError "proof module {moduleName.getId} was not imported"
  let declarations := env.header.moduleData[index]!.constants
  if declarations.isEmpty then
    throwError "proof module {moduleName.getId} exports no declarations"
  -- These axioms are Lean's usual foundation for propositions, quotients and classical logic.
  let reviewed := [`propext, `Quot.sound, `Classical.choice]
  let mut used : NameSet := {}
  for declaration in declarations do
    -- The compiler also emits unsafe declarations for code generation. The
    -- kernel cannot use them as dependencies of safe proofs or definitions.
    unless declaration.isUnsafe do
      for axiomName in ← collectAxioms declaration.name do
        if reviewed.contains axiomName then
          used := used.insert axiomName
        else
          logError m!"{declaration.name} depends on unreviewed axiom {axiomName}"
  logInfo m!"{moduleName.getId} uses reviewed axioms {reviewed.filter used.contains}"
