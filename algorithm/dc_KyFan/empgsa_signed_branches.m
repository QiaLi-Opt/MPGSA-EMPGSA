function [rows,signs,gaps] = empgsa_signed_branches(X,K,mu,eta,G,limit)
% Keep at most limit signed branches, prioritizing exact active branches.
% A call without a limit enumerates all near-active branches.
if nargin < 6
    limit = Inf;
else
    validateattributes(limit, {'numeric'}, {'scalar','integer','positive','finite'});
end
[rows,signs,gaps,capped] = limited_signed_branches(X,K,mu,eta,limit);
if ~capped
    return;
end
% Rebuild the list at the cap so near-active branches cannot displace exact ones.
x=X(:);
a=sort(abs(x),'descend');
cutoff=a(K);
fixed=find(abs(x)>cutoff);
optional=find(abs(x)==cutoff);
slots=K-numel(fixed);
[~,order]=sort(abs(G(optional)),'descend');
optional=optional(order);
exactWays=1;
for j=1:min(slots,numel(optional)-slots)
    exactWays=exactWays*(numel(optional)-j+1)/j;
    if exactWays>limit
        break;
    end
end
if cutoff==0
    exactWays=exactWays*2^slots;
end
exactRows=zeros(min(limit,round(exactWays)),K);
exactSigns=zeros(size(exactRows));
fixedSigns=sign(x(fixed)).';
number=0;
% Visit small prefixes of the gradient-ranked positions first.
for last=slots:numel(optional)
    prefix=1:slots-1;
    while true
        extra=optional([prefix,last]);
        if cutoff==0
            preferred=-sign(G(extra));
            preferred(preferred==0)=1;
            combinations=min(2^slots,size(exactRows,1)-number);
        else
            preferred=sign(x(extra));
            combinations=1;
        end
        for mask=0:combinations-1
            symbol=preferred(:).';
            if cutoff==0
                flip=mod(floor(mask./2.^(0:slots-1)),2)==1;
                symbol(flip)=-symbol(flip);
            end
            number=number+1;
            exactRows(number,:)=[fixed.',extra(:).'];
            exactSigns(number,:)=[fixedSigns,symbol];
        end
        if number==size(exactRows,1)
            break;
        end
        advance=find(prefix < (last-slots+1:last-1),1,'last');
        if isempty(advance)
            break;
        end
        prefix(advance:end)=prefix(advance)+(1:numel(prefix)-advance+1);
    end
    if number==size(exactRows,1)
        break;
    end
end
assert(number==size(exactRows,1));
% Fill any remaining slots from the bounded near-active list.
near=find(gaps>0);
[~,order]=sort(gaps(near),'ascend');
selected=near(order(1:limit-number));
rows=[exactRows;rows(selected,:)];
signs=[exactSigns;signs(selected,:)];
gaps=[zeros(number,1);gaps(selected)];
end

function [branchRows, branchSigns, branchGaps, truncated] = limited_signed_branches(X,K,mu,eta,limit)
% Enumerate until the candidate list is full or the search is exhausted.

truncated = false;
values = X(:);
numEntries = numel(values);
validateattributes(K, {'numeric'}, {'scalar','integer','>=',1,'<=',numEntries});
validateattributes(mu, {'numeric'}, {'scalar','real','finite','nonnegative'});
validateattributes(eta, {'numeric'}, {'scalar','real','finite','positive'});

if mu == 0
    % The penalty has only one distinct linear branch: the zero function.
    branchRows = zeros(1,0);
    branchSigns = zeros(1,0);
    branchGaps = 0;
    return;
end

[magnitudes, positions] = sort(abs(values), 'descend');
alignedSigns = ones(numEntries,1);
alignedSigns(values(positions) < 0) = -1;

branchRows = zeros(0,K);
branchSigns = zeros(0,K);
branchGaps = zeros(0,1);
chosenRanks = zeros(1,K);
chosenSigns = zeros(1,K);
nextRank = ones(1,K);
tryAligned = true(1,K);
prefixGap = zeros(1,K);
depth = 1;

while depth > 0
    rank = nextRank(depth);
    if rank > numEntries - (K-depth)
        depth = depth - 1;
        continue;
    end

    % At slot depth, rank >= depth, so every contribution is nonnegative.
    alignedGap = prefixGap(depth) + mu * (magnitudes(depth) - magnitudes(rank));
    if alignedGap >= eta
        % Later ranks have no larger magnitude, even with their best sign.
        depth = depth - 1;
        continue;
    end

    branchSign = alignedSigns(rank);
    if tryAligned(depth)
        gap = alignedGap;
        tryAligned(depth) = false;
    else
        gap = alignedGap + 2 * mu * magnitudes(rank);
        branchSign = -branchSign;
        nextRank(depth) = rank + 1;
        tryAligned(depth) = true;
        if gap >= eta
            continue;
        end
    end

    chosenRanks(depth) = rank;
    chosenSigns(depth) = branchSign;
    if depth == K
        if numel(branchGaps) == limit
            truncated = true;
            return;
        end
        branchRows(end+1,:) = positions(chosenRanks);
        branchSigns(end+1,:) = chosenSigns;
        branchGaps(end+1,1) = gap;
    else
        depth = depth + 1;
        nextRank(depth) = rank + 1;
        tryAligned(depth) = true;
        prefixGap(depth) = gap;
    end
end
end
