function [I,J] = itriu(sz,k)
%ITRIU Upper-triangular indices in column-major order.
% [I,J]=itriu(SZ,K) agrees with find(triu(ones(SZ),K)); a single output
% returns linear indices. This supplies the upper option of DuplicationM.
if nargin < 2, k=0; end
if isscalar(sz), sz=[sz,sz]; end
validateattributes(sz,{'numeric'},{'vector','numel',2,'integer','nonnegative','finite'});
validateattributes(k,{'numeric'},{'scalar','integer','finite'});
m=sz(1); n=sz(2);
counts=max(0,min(m,(1:n)-k));
I=zeros(sum(counts),1);
J=zeros(sum(counts),1);
offset=0;
for column=1:n
    height=counts(column);
    if height>0
        indices=offset+(1:height);
        I(indices)=(1:height)';
        J(indices)=column;
        offset=offset+height;
    end
end
if nargout<2, I=I+(J-1)*m; end
end
