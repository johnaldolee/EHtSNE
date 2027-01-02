function test_ehtsne()
% Tests of the Matlab/Octave code (run with: test_ehtsne)
here = fileparts(mfilename('fullpath'));
addpath(fileparts(here));
if exist('OCTAVE_VERSION','builtin'), randn('seed',1); else, rng(1); end

% median selection, including the tiny sizes found in the leaves
for n = [1:9,50,51]
    x = round(10*randn(n,1));
    [y,i,m] = minmedmax(x);
    s = sort(x);
    assert(isequal(y,x(i)) && m==ceil(n/2) && y(m)==s(m));
    assert(y(1)==s(1) && y(end)==s(end));
end

% tree: balanced leaves that partition the data
for n = [4,5,7,8,100,257]
    for btt = 0:1
        T = binatree(randn(n,3),btt);
        k = cellfun(@numel,T.L);
        assert(numel(k)==2^floor(log2(n)) && all(k>=1 & k<=2));
        assert(isequal(sort(vertcat(T.L{:})),(1:n)'));
    end
end

% embedding with basictsne: two blobs stay apart, order is preserved
X = [randn(40,5);randn(40,5)+8];
[~,Y,T,E,Ys,Xs] = evalc('ehtsne(X,10,100,1,false,true)');
assert(isequal(size(Y),[80,2]) && all(isfinite(Y(:))));
assert(numel(Ys)==7 && size(Ys{2},1)==4 && size(Xs{end},1)==80);
c1 = mean(Y(1:40,:)); c2 = mean(Y(41:80,:));
in = all(sum(bsxfun(@minus,Y(1:40,:),c1).^2,2)<sum(bsxfun(@minus,Y(1:40,:),c2).^2,2));
assert(in);

% any other method through a function handle
fun = @(X,Y0,pxt,itr) deal(Y0+1,NaN);
[~,Y] = evalc('ehtsne(X,10,100,1,false,fun)');
assert(isequal(size(Y),[80,2]) && all(isfinite(Y(:))));

disp('test_ehtsne: all tests passed');
