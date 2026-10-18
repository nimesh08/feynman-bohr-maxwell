OPENQASM 3.0;
bit[4] c;
#pragma braket verbatim
box {
  rx(1.5707963267948966) $103;
  rx(1.5707963267948966) $103;
  rx(1.5707963267948966) $35;
  rx(1.5707963267948966) $35;
}
c[0] = measure $99;
c[1] = measure $103;
c[2] = measure $81;
c[3] = measure $35;
