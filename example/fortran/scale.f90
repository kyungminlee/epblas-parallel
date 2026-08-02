! Minimal downstream consumer of the kind10 (long double) overlay from
! Fortran — the usage doc/user/usage.md documents as primary.
!
! The overlays implement the gfortran BLAS ABI, so ESCAL is called exactly as
! the eplinalg baseline's would be: no interface block, no binding, no C in
! sight. Build it with the CMakeLists.txt beside this file against an installed
! epblas-parallel.
program scale
   implicit none
   ! kind10 == the 80-bit extended type gfortran gives for 18 decimal digits.
   integer, parameter :: wp = selected_real_kind(18)
   integer, parameter :: n = 5
   real(wp) :: x(n)
   integer :: i

   do i = 1, n
      x(i) = real(i, wp)
   end do

   call escal(n, 2.0_wp, x, 1)

   print '(A)', 'epblas-parallel — escal(alpha=2) result:'
   do i = 1, n
      print '(A,I0,A,F6.1)', '  x(', i, ') = ', x(i)
   end do
end program scale
