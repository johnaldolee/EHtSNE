function build_mex()
% Compile the optional MEX file (Matlab or Octave).
% Without it, binatree falls back to the built-in function 'sort'.
here = fileparts(mfilename('fullpath'));
old = cd(here);
try
    mex('minmedmax_mex.c');
catch err
    cd(old);
    rethrow(err);
end
cd(old);
