! Minimal downstream consumer of the kind10 (long double) and multifloats
! (double-double) overlays from Fortran — the usage doc/user/usage.md
! documents as primary.
!
! The overlays implement the gfortran BLAS ABI, so ESCAL is called exactly as
! the eplinalg baseline's would be: no interface block, no binding, no C in
! sight. Build it with the CMakeLists.txt beside this file against an installed
! epblas-parallel.
!
! MSCAL is here for the same reason, and makes a further point: the mw overlay
! is C++ underneath, yet this program enables no C and no CXX and calls it the
! same way. A double-double element is two doubles (hi, lo), so the array below
! holds n elements in 2*n doubles and alpha is a pair — that packing is the ABI,
! not a Fortran workaround.
program scale
   implicit none
   ! kind10 == the 80-bit extended type gfortran gives for 18 decimal digits.
   integer, parameter :: wp = selected_real_kind(18)
   integer, parameter :: dp = selected_real_kind(15)
   integer, parameter :: n = 5
   real(wp) :: x(n)
   real(dp) :: m(2*n), malpha(2)
   integer :: i

   do i = 1, n
      x(i) = real(i, wp)
      m(2*i - 1) = real(i, dp)
      m(2*i)     = 0.0_dp
   end do
   malpha = [2.0_dp, 0.0_dp]

   call escal(n, 2.0_wp, x, 1)
   call mscal(n, malpha, m, 1)

   print '(A)', 'epblas-parallel — escal(alpha=2) result:'
   do i = 1, n
      print '(A,I0,A,F6.1)', '  x(', i, ') = ', x(i)
   end do

   print '(A)', 'mscal(alpha=2) result (high parts):'
   do i = 1, n
      print '(A,I0,A,F6.1)', '  m(', i, ') = ', m(2*i - 1)
   end do

   ! Doubling a small integer is exact in both formats, so the results are
   ! compared for equality and a wrong one fails the run.
   do i = 1, n
      if (x(i) /= real(2*i, wp) .or. m(2*i - 1) /= real(2*i, dp)) error stop 1
   end do
end program scale
