<?xml version='1.0' encoding='ISO-8859-1'?>
<case codeversion="1.0" codename="AlienBench" xml:lang="en">
  <arcane>
    <title>Test unitaires des solveurs lineaires</title>
    <timeloop>BenchLoop</timeloop>
  </arcane>

  <arcane-post-processing>
    <output-period>1</output-period>
    <output>
      <variable>U</variable>
      <variable>X</variable>
      <variable>K</variable>
      <variable>S</variable>
    </output>
  </arcane-post-processing>

  <mesh>
    <meshgenerator>
      <cartesian>
        <origine>0. 0. 0.</origine>
        <nsd>2 1 1</nsd>
        <lx nx="10">1.</lx>
        <ly ny="10">1.</ly>
        <lz nz="10">1.</lz>
      </cartesian>
    </meshgenerator>
  </mesh>


    <alien-bench>
      <redistribution>false</redistribution>
      <use-accelerator>false</use-accelerator>
      <!-- big diagonal-coefficient keep diagonal dominant matrix -->
      <diagonal-coefficient>10.</diagonal-coefficient>
      <homogeneous>true</homogeneous>
      <block-size>2</block-size>
      <use-block-mode>false</use-block-mode>
      <lambdax>0.125</lambdax>
      <lambday>0.25</lambday>
      <alpha>10.</alpha>
      <sigma>1000000.</sigma>
      <epsilon>0.01</epsilon>
      <zero-rhs>false</zero-rhs>
      <nb-resolutions>1</nb-resolutions>
      <linear-solver name="AlienCoreSolver">
        <backend>SimpleCSR</backend>
        <solver>BCGS</solver>
        <!--preconditioner>ILU0</preconditioner-->
        <!--preconditioner>ChebyshevPoly</preconditioner-->
        <preconditioner>CxrAMG</preconditioner>
        <relax-solver>ILU0</relax-solver>
        <amg-solver name="HypreSolver">
           <solver>AMG</solver>
           <preconditioner>None</preconditioner>
           <num-iterations-max>1</num-iterations-max>
           <stop-criteria-value>1e-8</stop-criteria-value>
           <verbose>true</verbose>
           <output-level>1</output-level>
        </amg-solver>
        <max-iter>1000</max-iter>
        <tol>1.e-12</tol>
        <output-level>1</output-level>
      </linear-solver>
  </alien-bench>
</case>
